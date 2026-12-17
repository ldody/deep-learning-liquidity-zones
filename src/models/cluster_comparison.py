"""Sensitivity study on individual LOB snapshots. Never writes production labels."""
import argparse
from datetime import datetime
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score, silhouette_score

from clustering import HDBSCAN_model
from clustering_preprocessing import ClusteringPreprocess

ROOT = Path(__file__).resolve().parents[2]


def candidates(tick):
    yield "legacy", HDBSCAN_model(tick).model_build()
    for m in (2, 4):
        for size in (3, 5, 8):
            yield f"hdbscan_size{size}_samples{m}", hdbscan.HDBSCAN(
                min_cluster_size=size, min_samples=m)
        for eps in (1.1, 1.5, 2.1):
            yield f"dbscan_eps{eps}_samples{m}", DBSCAN(eps=eps, min_samples=m)


def compare(snapshot, asset):
    tick = asset["Tick_step"]
    frame = ClusteringPreprocess().LOB_preprocessing(snapshot.copy(), asset)
    # Preprocessing appends extra local peaks. Score each original level once.
    levels = frame.drop_duplicates(["price", "side"])
    if len(levels) < 9:
        raise ValueError("Too few price levels")
    raw = frame[["price", "side", "smoothed_size"]].to_numpy(float)
    features = raw.copy()
    features[:, 0] /= tick
    features[:, 1] *= 100000
    features[:, 2] *= np.sqrt(10)
    for key, model in candidates(tick):
        labels = model.fit_predict(raw if key == "legacy" else features)[levels.index]
        if key == "legacy":
            reference = labels
        keep = labels >= 0
        assigned = levels.loc[keep].assign(zone=labels[keep])
        grouped = assigned.groupby("zone")
        k = grouped.ngroups
        scores = []
        for side in (-1, 1):
            selected = keep & (levels.side.to_numpy() == side)
            if 1 < np.unique(labels[selected]).size < selected.sum():
                scores.append(silhouette_score(features[levels.index][selected][:, [0, 2]],
                                               labels[selected]))
        yield dict(setting=key, zones=k, levels=len(levels), noise_fraction=1-keep.mean(),
                   volume_coverage=assigned["size"].sum()/levels["size"].sum(),
                   mixed_side_zones=int((grouped.side.nunique() > 1).sum()),
                   sides_scored=len(scores), within_side_silhouette=np.mean(scores) if scores else np.nan,
                   agreement_with_legacy=adjusted_rand_score(reference, labels))


def run(path, start, end, limit, output=None, per_day=0):
    asset = pd.read_csv(ROOT / "data/assets.csv").set_index("ISIN").loc[path.name.split("_")[0]].copy()
    asset["range"] = asset["1min"]
    book = pd.read_parquet(path)
    if "index" in book:
        book = book.set_index("index")
    book = book.loc[(book.index >= pd.Timestamp(start)) &
                    (book.index < pd.Timestamp(end) + pd.Timedelta(days=1))]
    book = book.between_time("09:00", "17:00").sort_index(kind="stable")
    rows = []
    skipped = []
    previous_day = None
    for i, (minute, group) in enumerate(book.groupby(book.index.floor("min"))):
        if limit and i >= limit:
            break
        if previous_day != minute.date():
            previous_day, daily_count = minute.date(), 0
        if per_day and daily_count >= per_day:
            continue
        daily_count += 1
        last = group.index.max()
        snap = group.loc[[last]].rename_axis("index").reset_index().drop_duplicates().reset_index(drop=True)
        if not {"Buy", "Sell"}.issubset(snap.side):
            skipped.append((minute, "Missing book side"))
            continue
        try:
            comparison = list(compare(snap, asset))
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
