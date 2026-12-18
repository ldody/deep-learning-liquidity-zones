"""Complete the 33-setting LOB comparison with economic zone selection."""
import argparse
import json
import os
import shutil
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.base import clone
from sklearn.cluster import KMeans, OPTICS, cluster_optics_xi
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from liquidity import PROTOCOL, Liquidity, OffGridPrices
from cluster_comparison import candidates, compare, load_book
from clustering_preprocessing import ClusteringPreprocess

K = (3, 5, 8, 10)
SEED = 42
STARTS = dict(kmeans=10, gmm=3)
BASE = {key for key, _ in candidates(1.)}


def extensions():
    for k in K:
        yield f"kmeans_k{k}", KMeans(n_clusters=k, n_init=STARTS["kmeans"], random_state=SEED), k
        for cov in ("full", "diag", "spherical"):
            yield f"gmm_k{k}_{cov}", GaussianMixture(
                n_components=k, covariance_type=cov, n_init=STARTS["gmm"], random_state=SEED), k
    for m in (3, 5):
        for xi in (.05, .10):
            yield f"optics_samples{m}_xi{xi:.2f}", OPTICS(min_samples=m, xi=xi, n_jobs=1), m


GRID = BASE | {key for key, _, _ in extensions()}


def side_partitions(features, unique):
    """Fit within each side. Keep integer zone IDs distinct across sides."""
    graphs = {}
    for name, model, minimum in extensions():
        labels = np.full(len(features), -1, dtype=int)
        offset, status = 0, "ok"
        for sign in (-1, 1):
            mask = features[:, 1] * sign > 0
            if mask[unique].sum() < minimum:
                status = "insufficient_levels"
                continue
            x = features[mask][:, [0, 2]].copy()
            x[:, 0] -= x[:, 0].min()
            if isinstance(model, OPTICS):
                # Xi changes extraction only. Reuse the ordering for this side.
                key = sign, minimum
                # Replicated peaks produce zero reachability distances in xi extraction.
                with np.errstate(divide="ignore", invalid="ignore"):
                    if key not in graphs:
                        graphs[key] = clone(model).fit(x)
                    graph = graphs[key]
                    part, _ = cluster_optics_xi(
                        reachability=graph.reachability_, predecessor=graph.predecessor_,
                        ordering=graph.ordering_, min_samples=minimum, xi=model.xi)
            else:
                part = model.fit_predict(x)
                if isinstance(model, GaussianMixture) and not model.converged_:
                    status = "unconverged"
            labels[mask] = np.where(part < 0, -1, part + offset)
            offset = int(labels.max()) + 1
        yield name, labels, status


def save_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def run(path, start, end, output, limit=0, per_day=0, protocol=PROTOCOL, stride=1, replay=None, band_grid=False):
    grid = GRID
    if band_grid:
        import tick_recovery
        if replay or path.name.split("_")[0] not in tick_recovery.ASSETS:
            raise ValueError("Banded recovery requires an original Alstom or Eurofins book")
        grid = GRID - {"legacy"}
        protocol = dict(protocol, grid_version="rts11_band5_v1")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "worker.lock"), timeout=0), threadpool_limits(limits=1):
        signature = dict(source=path.name, size=path.stat().st_size, mtime=path.stat().st_mtime_ns,
                         start=start, end=end, limit=limit, per_day=per_day, seed=SEED,
                         grid=sorted(grid), starts=STARTS, protocol=protocol, stride=stride, replay=str(replay),
                         assets_mtime=(Path(__file__).resolve().parents[2] / "data/assets.csv").stat().st_mtime_ns)
        if replay:
            prior = json.loads((replay / "config.json").read_text())
            if not (replay/"complete.json").exists() or any(
                    prior.get(k) != v for k,v in signature.items() if k not in ("protocol","replay")):
                raise ValueError("Replay requires completed matching source, dates, stride and grid")
        config = output / "config.json"
        if config.exists() and json.loads(config.read_text()) != signature:
            raise ValueError("Inputs changed. Use a fresh run directory.")
        config.write_text(json.dumps(signature, indent=2))
        if all((output / name).is_file() for name in ("complete.json", "snapshots.csv", "summary.csv", "skipped.csv")):
            print("Already complete", output)
            return
        asset, keys, latest, groups = load_book(path, start, end, limit, per_day, protocol["horizons"], stride)
        deltas = {h: pd.Timedelta(minutes=h) for h in protocol["horizons"]}
        prep = ClusteringPreprocess()
        checkpoint = output / "chunks"
        checkpoint.mkdir(exist_ok=True)
        started = monotonic()
        parts, omissions = [], []
        for first in range(0, len(keys), 100):
            chunk = checkpoint / f"{first:06d}.csv"
            skips = chunk.with_suffix(".skipped.csv")
            parts.append(chunk)
            omissions.append(skips)
            cache = chunk.with_suffix(".parquet")
            if chunk.exists() and skips.exists() and cache.exists():
                continue
            rows, skipped, saved = [], [], []
            if replay:
                old = replay / "chunks" / chunk.name
                raw = pd.read_csv(old, parse_dates=["minute"]).groupby("minute")
                labels = pd.read_parquet(old.with_suffix(".parquet")).groupby("minute")
                omissions_old = pd.read_csv(old.with_suffix(".skipped.csv"), parse_dates=["minute"])
                skipped = list(omissions_old.itertuples(index=False, name=None))
            for minute in keys[first:first+100]:
                last = latest.loc[minute]
                if replay and minute not in raw.groups:
                    continue
                snap = groups.get_group(last)
                if not {"Buy", "Sell"}.issubset(snap.side):
                    skipped.append((minute, "Missing book side"))
                    continue
                later = {h: groups.get_group(latest.loc[minute+delta])
                         for h, delta in deltas.items() if minute+delta in latest.index}
                membership = {"minute": minute}
                try:
                    if replay:
                        levels = labels.get_group(minute)
                        evaluator = Liquidity(levels, asset["Tick_step"], later, protocol)
                        scores = raw.get_group(minute).to_dict("records")
                        for row in scores:
                            valid = row["fit_status"] == "ok" and not row["mixed_side_zones"]
                            row.update(evaluator.score(levels[row["setting"]].to_numpy(), valid))
                    else:
                        fit_asset = asset
                        if band_grid:
                            snap, later, fit_asset = tick_recovery.transform(snap, later, asset)
                        scores = list(compare(snap, fit_asset, prep, extra=side_partitions, current_only=band_grid,
                                              protocol=protocol, later=later, memberships=membership))
                        if band_grid:
                            tick_recovery.restore(scores, membership)
                        saved.append(pd.DataFrame(membership))
                except OffGridPrices as exc:
                    if replay:
                        raise  # Saved memberships must reproduce the original sample.
                    skipped.append((minute, str(exc)))
                    print(f"Skipped {minute} snapshot={last} {exc}", flush=True)
                    continue
                except ValueError as exc:
                    if str(exc) != "Too few price levels":
                        raise
                    skipped.append((minute, str(exc)))
                    continue
                if len(scores) != len(grid) or {r["setting"] for r in scores} != grid:
                    raise ValueError(f"Incomplete grid at {minute}")
                rows.extend(dict(r, minute=minute, snapshot=last, source=path.name) for r in scores)
            temp = cache.with_suffix(".tmp")
            if replay:
                shutil.copyfile(old.with_suffix(".parquet"), temp)
            else:
                levels = pd.concat(saved, ignore_index=True) if saved else pd.DataFrame(columns=["minute"])
                levels.to_parquet(temp, index=False)
            os.replace(temp, cache)
            save_csv(pd.DataFrame(skipped, columns=["minute", "reason"]), skips)
            save_csv(pd.DataFrame(rows) if rows else pd.DataFrame(columns=["minute"]), chunk)
            done = min(first+100, len(keys))
            print(f"Snapshot {done}/{len(keys)} ({done/len(keys):.1%}), {monotonic()-started:.1f}s elapsed", flush=True)
        if not parts:
            raise ValueError("No observed minutes in the requested period")
        data = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        skipped = pd.concat([pd.read_csv(p) for p in omissions], ignore_index=True)
        if len(data) != (len(keys)-len(skipped))*len(grid):
            raise ValueError("Incomplete checkpoint set")
        save_csv(skipped, output / "skipped.csv")
        if data.empty:
            raise ValueError("No eligible snapshots. Inspect skipped.csv and verify Tick_step.")
        save_csv(data.groupby("setting").mean(numeric_only=True).reset_index(), output / "summary.csv")
        save_csv(data, output / "snapshots.csv")
        info = dict(source=path.name, protocol=protocol, settings=len(grid),
                    off_grid=int(skipped.reason.str.startswith("Off-grid prices", na=False).sum()) if len(skipped) else 0,
                    minutes=data.minute.nunique(), skipped=len(skipped),
                    fit_status=data.fit_status.value_counts().to_dict())
        (output / "complete.json").write_text(json.dumps(info, indent=2))
        print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-ticks", type=int, default=10)
    parser.add_argument("--density", type=float, default=1.5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--per-day", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--band-grid", action="store_true")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("Stride must be positive")
    if args.max_ticks < 1 or not np.isfinite(args.density) or args.density < 1:
        parser.error("Require positive width and finite density >= 1")
    run(args.book, args.start, args.end, args.output, args.limit, args.per_day,
        dict(PROTOCOL, max_ticks=args.max_ticks, density=args.density), args.stride, args.replay, args.band_grid)
