"""Standalone same-side interval and volume audit. Does not modify clustering jobs."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cluster_comparison import ROOT, candidates, load_book
from cluster_full import side_partitions
from clustering import HDBSCAN_model
from clustering_preprocessing import ClusteringPreprocess


def measure(prices, sides, volume, labels, tick):
    """Each original level occurs once. All interval arithmetic uses inclusive ticks."""
    zones = []
    nested = partial = adjacent = old_nested = old_partial = 0
    spans = covered = covered_twice = 0
    inside = 0.0
    for sign in (1, -1):
        side = sides == sign
        if not side.any() or volume[side].sum() <= 0:
            raise ValueError("Empty book side")
        anchor = prices[side].min()
        offsets = (prices-anchor)/tick
        ticks = np.rint(offsets).astype(int)
        if not np.allclose(offsets[side], ticks[side], rtol=0, atol=1e-5):
            raise ValueError("Off-grid prices. Check Tick_step before measuring width.")
        depth = np.zeros(ticks[side].max()+1, dtype=int)
        local = []
        for label in np.unique(labels[side & (labels >= 0)]):
            mask = side & (labels == label)
            a, b = ticks[mask].min(), ticks[mask].max()
            size = volume[mask].sum()
            depth[a:b+1] += 1
            local.append(dict(side=sign, cluster=label, price_min=prices[mask].min(),
                              price_max=prices[mask].max(), lo=a, hi=b, ticks=b-a+1,
                              size=size, ratio=size/volume.sum(), side_ratio=size/volume[side].sum(),
                              density=size/(max(1, b-a)*tick), volume_per_tick=size/(b-a+1)))
        inside += volume[side][depth[ticks[side]] > 0].sum()
        spans += len(depth)
        covered += (depth > 0).sum()
        covered_twice += (depth > 1).sum()
        local.sort(key=lambda z: (z["lo"], -z["hi"]))
        for i, z in enumerate(local):
            if i:
                prev = local[i-1]["hi"]
                old_nested += int(prev > z["hi"])
                old_partial += int(z["lo"] < prev <= z["hi"])
            for other in local[:i]:
                if other["hi"] >= z["hi"]:
                    nested += 1
                elif other["hi"] >= z["lo"]:
                    partial += 1
                elif other["hi"]+1 == z["lo"]:
                    adjacent += 1
        kept = []
        for z in sorted(local, key=lambda z: (-z["density"], -z["size"], z["lo"])):
            z["retained"] = all(z["hi"]+1 < k["lo"] or k["hi"]+1 < z["lo"] for k in kept)
            if z["retained"]:
                kept.append(z)
        zones.extend(local)

    chosen = sorted((z for z in zones if z["retained"]), key=lambda z: -z["size"])[:10]
    top_inside = 0.
    for z in zones:
        z["top10"] = z in chosen
        mask = (sides == z["side"]) & (prices >= z["price_min"]) & (prices <= z["price_max"])
        z["enclosed_volume"] = volume[mask].sum()
        if z["top10"]:
            top_inside += z["enclosed_volume"]
    top_inside /= volume.sum()
    share = sum(z["ratio"] for z in zones)
    top_share = sum(z["ratio"] for z in chosen)
    top_span = sum(z["ticks"] for z in chosen)/spans
    return dict(zones=len(zones), assigned_volume=share, price_coverage=covered/spans,
                enclosed_volume_share=inside/volume.sum(), top10_enclosed_share=top_inside,
                top10_enclosed_excess=top_inside-top_span,
                mean_width_ticks=np.mean([z["ticks"] for z in zones]) if zones else np.nan,
                previous_nested=old_nested, previous_partial=old_partial,
                nested_pairs=nested, partial_pairs=partial, adjacent_pairs=adjacent,
                overlap_tick_share=covered_twice/covered if covered else 0.,
                retained=sum(z["retained"] for z in zones), top10_zones=len(chosen),
                top10_volume=top_share, top10_price=top_span, top10_excess=top_share-top_span), zones


def audit(path, start, end, per_day):
    asset, keys, last, groups = load_book(path, start, end, 0, 0)
    tick = asset["Tick_step"]
    prep = ClusteringPreprocess()
    for day, minutes in keys.to_series().groupby(keys.normalize()):
        if per_day:
            minutes = minutes.iloc[np.linspace(0, len(minutes)-1, min(per_day, len(minutes)), dtype=int)]
        for minute in minutes:
            snap = groups.get_group(last.loc[minute])
            if not {"Buy", "Sell"}.issubset(snap.side):
                continue
            frame = prep.LOB_preprocessing(snap, asset)
            levels = frame.drop_duplicates(["price", "side"])
            if len(levels) < 9 or levels.side.nunique() < 2:
                continue
            raw = frame[["price", "side", "smoothed_size"]].to_numpy(float)
            x = raw * np.array([1., 100000, np.sqrt(10)])
            x[:, 0] = raw[:, 0]/tick
            def partitions():
                for name, model in candidates(tick):
                    yield name, model.fit_predict(HDBSCAN_model(tick).distances(raw) if name == "legacy" else x), "ok"
                yield from side_partitions(x, levels.index)
            for name, labels, status in partitions():
                meta = dict(asset=path.name.split("_")[0], minute=minute, snapshot=last.loc[minute],
                            setting=name, fit_status=status)
                metrics, zones = measure(levels.price.to_numpy(), levels.side.to_numpy(),
                                         levels["size"].to_numpy(), labels[levels.index], tick)
                yield dict(meta, **metrics), [dict(meta, **z) for z in zones]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("books", nargs="+", type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--per-day", type=int, default=10)
    args = parser.parse_args()
    out = ROOT/"results/zone_audit"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    rows, intervals = [], []
    with threadpool_limits(1):
        for book in args.books:
            for row, zones in audit(book, args.start, args.end, args.per_day):
                rows.append(row)
                intervals.extend(zones)
    data = pd.DataFrame(rows)
    if data.empty:
        raise ValueError("No eligible snapshots")
    data.to_csv(out/"snapshots.csv", index=False)
    pd.DataFrame(intervals).to_csv(out/"zones.csv", index=False)
    data["valid"] = data.fit_status.eq("ok").astype(float)
    data["any_overlap"] = (data.nested_pairs + data.partial_pairs > 0).astype(float)
    by_asset = data.groupby(["asset", "setting"]).mean(numeric_only=True)
    by_asset.to_csv(out/"by_asset.csv")
    by_asset.groupby("setting").mean().to_csv(out/"summary.csv")


if __name__ == "__main__":
    main()
