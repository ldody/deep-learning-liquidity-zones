"""Small chronological pilot. Save memberships once so thresholds can be replayed."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
from cluster_comparison import candidates, load_book, ROOT
from cluster_full import side_partitions
from clustering import HDBSCAN_model
from clustering_preprocessing import ClusteringPreprocess


def collect(path, out):
    asset, keys, last, groups = load_book(path, "2023-10-02", "2023-10-31", 0, 0)
    tick = asset["Tick_step"]
    prep = ClusteringPreprocess()
    scores, memberships, books = [], [], []
    for day in keys.normalize().unique():
        for clock in ("09:30", "11:00", "12:30", "14:00", "16:30"):
            t = day + pd.Timedelta(clock + ":00")
            if t not in last.index:
                continue
            frame = prep.LOB_preprocessing(groups.get_group(last[t]), asset)
            levels = frame.drop_duplicates(["price", "side"])
            if len(levels) < 9 or levels.side.nunique() != 2:
                continue
            raw = frame[["price", "side", "smoothed_size"]].to_numpy(float)
            x = raw.copy()
            x[:, 0] /= tick
            x[:, 1] *= 100000
            x[:, 2] *= np.sqrt(10)
            price = np.rint(levels.price.to_numpy()/tick).astype(int)
            side = levels.side.to_numpy()
            vol = levels["size"].to_numpy(float)
            future = t + pd.Timedelta(minutes=5)
            if future in last.index:
                book = groups.get_group(last[future])
                books.append(pd.DataFrame(dict(minute=t, side=np.where(book.side=="Buy", 1, -1),
                    price=np.rint(book.price.to_numpy()/tick).astype(int), volume=book["size"].to_numpy())))
            def partitions():
                for name, model in candidates(tick):
                    yield name, model.fit_predict(HDBSCAN_model(tick).distances(raw) if name == "legacy" else x), "ok"
                yield from side_partitions(x, levels.index)
            labels = pd.DataFrame(dict(minute=t, price=price, side=side, volume=vol, tick_size=tick))
            for name, full, status in partitions():
                lab = full[levels.index]
                labels[name] = lab
                keep = lab >= 0
                mixed = len(np.intersect1d(lab[keep & (side==1)], lab[keep & (side==-1)]))
                sil = []
                for sign in (-1, 1):
                    idx = keep & (side == sign)
                    if 1 < len(np.unique(lab[idx])) < idx.sum():
                        sil.append(silhouette_score(x[levels.index[idx]][:, [0,2]], lab[idx]))
                coverage = vol[keep].sum()/vol.sum()
                original = coverage * max(0, np.mean(sil)) if len(sil)==2 and not mixed and status=="ok" else 0.
                scores.append(dict(minute=t, setting=name, mixed=mixed, status=status,
                                   original=original, noise_selectivity=coverage-keep.mean()))
            memberships.append(labels)
        print(day.date(),len(memberships),flush=True)
    pd.concat(memberships).to_csv(out/"memberships.csv",index=False)
    pd.concat(books).to_csv(out/"future.csv",index=False)
    pd.DataFrame(scores).to_csv(out/"original.csv",index=False)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("book",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True)
    with threadpool_limits(1):
        collect(args.book,args.out)
