"""Sensitivity study on individual LOB snapshots. Never writes production labels."""
import argparse
from datetime import datetime
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from scipy.spatial.distance import cdist
from time import monotonic

from clustering import HDBSCAN_model
from clustering_preprocessing import ClusteringPreprocess

ROOT = Path(__file__).resolve().parents[2]


def agreement(left, right):
    """Adjusted Rand index for dense integer labels starting at -1 (noise)."""
    a, b = left.astype(np.int64) + 1, right.astype(np.int64) + 1
    def pairs(codes):
        counts = np.bincount(codes)
        return int(counts @ (counts - 1))
    joint = pairs(a * (b.max()+1) + b)
    x, y = pairs(a), pairs(b)
    total = len(a) * (len(a)-1)
    denominator = (x+y)*total - 2*x*y
    return 1.0 if not denominator else 2*(joint*total - x*y)/denominator


def candidates(tick):
    yield "legacy", HDBSCAN_model(tick).model_build(precomputed=True)
    for m in (2, 4):
        for size in (3, 5, 8):
            yield f"hdbscan_size{size}_samples{m}", hdbscan.HDBSCAN(
                min_cluster_size=size, min_samples=m)
        for eps in (1.1, 1.5, 2.1):
            yield f"dbscan_eps{eps}_samples{m}", DBSCAN(eps=eps, min_samples=m)


def compare(snapshot, asset, preprocessor=None, *, extra=None, cached=None, protocol=None, later=None, memberships=None, current_only=False):
    tick = asset["Tick_step"]
    frame = (preprocessor or ClusteringPreprocess()).LOB_preprocessing(snapshot, asset)
    # Preprocessing appends extra local peaks. Score each original level once.
    levels = frame.drop_duplicates(["price", "side"])
    if len(levels) < 9:
        raise ValueError("Too few price levels")
    if protocol is not None:
        from liquidity import Liquidity
        if memberships is not None:
            memberships.update({k: levels[k].to_numpy() for k in ("price","side","size")})
        evaluator = Liquidity(levels, tick, later, protocol)
    raw = frame[["price", "side", "smoothed_size"]].to_numpy(float)
    features = raw.copy()
    features[:, 0] /= tick
    features[:, 1] *= 100000
    features[:, 2] *= np.sqrt(10)
    # Every method is scored on the same unique levels and coordinates.
    side = levels.side.to_numpy()
    volumes = levels["size"].to_numpy(float)
    coords = features[levels.index][:, [0, 2]]
    distances = cdist(coords, coords)
    legacy = None if current_only else HDBSCAN_model(tick).distances(raw)
    def partitions():
        for key, model in candidates(tick):
            if current_only and key == "legacy":
                continue
            if cached is not None and key != "legacy":
                continue
            yield key, model.fit_predict(legacy if key == "legacy" else features), "ok"
        if extra is not None:
            yield from extra(features, levels.index)

    for key, all_labels, status in partitions():
        labels = all_labels[levels.index]
        if key == "legacy":
            reference = labels
        keep = labels >= 0
        zones = np.unique(labels[keep])
        mixed = np.intersect1d(labels[keep & (side == 1)], labels[keep & (side == -1)])
        scores = []
        for sign in (-1, 1):
            idx = np.flatnonzero(keep & (side == sign))
            groups, codes, counts = np.unique(labels[idx], return_inverse=True, return_counts=True)
            if 1 < len(groups) < len(idx):
                # Group distance sums. Singletons contribute zero as in sklearn.
                d = distances[np.ix_(idx, idx)]
                order = np.argsort(codes)
                sums = np.add.reduceat(d[:, order], np.r_[0, counts.cumsum()[:-1]], axis=1)
                own = (np.arange(len(idx)), codes)
                a = sums[own] / np.maximum(counts[codes] - 1, 1)
                sums[own] = np.inf
                b = (sums / counts).min(axis=1)
                values = np.divide(b-a, np.maximum(a, b), out=np.zeros_like(a),
                                   where=(counts[codes] > 1) & (np.maximum(a, b) > 0))
                scores.append(values.mean())
        result = dict(setting=key, zones=len(zones), levels=len(levels), noise_fraction=1-keep.mean(),
                   volume_coverage=volumes[keep].sum()/volumes.sum(),
                   mixed_side_zones=len(mixed),
                   sides_scored=len(scores), within_side_silhouette=np.mean(scores) if scores else np.nan,
                   agreement_with_legacy=np.nan if current_only else agreement(reference, labels))
        if cached is not None and key == "legacy":
            # Reference labels are needed for ARI and were never exported.
            previous = next(row for row in cached if row["setting"] == "legacy")
            fields = [name for name in result if name != "setting"]
            if not np.allclose([previous[k] for k in fields], [result[k] for k in fields],
                               atol=1e-7, rtol=1e-7, equal_nan=True):
                yield from compare(snapshot, asset, preprocessor, extra=extra)
                return
            for row in cached:
                yield dict(row, fit_status="reused")
            continue
        if extra is not None:
            result["fit_status"] = status
        if protocol is not None:
            if memberships is not None:
                memberships[key] = labels.astype(np.int32)
            result.update(evaluator.score(labels, status == "ok" and not len(mixed)))
        yield result


def load_book(path, start, end, limit, per_day, horizon=0, stride=1):
    asset = pd.read_csv(ROOT / "data/assets.csv").set_index("ISIN").loc[path.name.split("_")[0]].copy()
    asset["range"] = asset["1min"]
    book = pd.read_parquet(path)
    if "index" in book:
        book = book.set_index("index")
    book = book.loc[(book.index >= pd.Timestamp(start)) &
                    (book.index < pd.Timestamp(end) + pd.Timedelta(days=1))]
    book = book.between_time("09:00", "17:00")
    # Discard older snapshots before sorting the potentially multi-million-row book.
    timestamps = book.index.unique().sort_values()
    latest = pd.Series(timestamps, index=timestamps.floor("min")).groupby(level=0).last()
    keys = latest.index
    keys = keys[((keys.hour-9)*60 + keys.minute) % stride == 0]
    if limit:
        keys = keys[:limit]
    if per_day:
        keys = keys[keys.to_series().groupby(keys.normalize()).cumcount() < per_day]
    # Apply pilot limits before sorting or copying the individual book levels.
    needed = keys
    for h in np.atleast_1d(horizon):
        if h:
            needed = needed.union((keys + pd.Timedelta(minutes=int(h))).intersection(latest.index))
    book = book.loc[book.index.isin(latest.loc[needed])].rename_axis("index").reset_index()
    groups = book.drop_duplicates().groupby("index", sort=False)
    return asset, keys, latest, groups


def run(path, start, end, limit, output=None, per_day=0):
    asset, keys, latest, groups = load_book(path, start, end, limit, per_day)
    rows, skipped = [], []
    started = monotonic()
    preprocessor = ClusteringPreprocess()
    for i, minute in enumerate(keys, 1):
        if i == 1 or i % 100 == 0 or i == len(keys):
            print(f"Snapshot {i}/{len(keys)} ({i/len(keys):.1%}), "
                  f"{len(skipped)} skipped, {monotonic()-started:.1f}s elapsed", flush=True)
        last = latest.loc[minute]
        snap = groups.get_group(last)
        if not {"Buy", "Sell"}.issubset(snap.side):
            skipped.append((minute, "Missing book side"))
            continue
        try:
            comparison = list(compare(snap, asset, preprocessor))
        except ValueError as exc:
            if str(exc) != "Too few price levels":
                raise
            skipped.append((minute, str(exc)))
            continue
        for row in comparison:
            rows.append(dict(minute=minute, snapshot=last, source=path.name, **row))
    if not rows:
        raise ValueError("No snapshots in requested period")
    out = output or ROOT / "results/cluster_comparison" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    scores = pd.DataFrame(rows)
    pd.DataFrame(skipped, columns=["minute", "reason"]).to_csv(out / "skipped.csv", index=False)
    scores.to_csv(out / "snapshots.csv", index=False)
    scores.groupby("setting").mean(numeric_only=True).to_csv(out / "summary.csv")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--per-day", type=int, default=0, help="Pilot limit per observed session")
    args = parser.parse_args()
    run(args.book, args.start, args.end, args.limit, args.output, args.per_day)
