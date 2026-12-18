"""Select clustering settings on daily cluster-adjusted Eval without refitting."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from structure_report import adjust, paired


def analyze(source, out):
    keys = ["setting", "mode"]
    scores = ["eval_cluster", "quality", "strict_elc"]
    data = pd.read_csv(source, usecols=["day", "asset", "mixed", *keys, *scores])
    dates = sorted(data.day.unique())
    if (len(dates) != 22 or data.asset.nunique() != 39
            or data.duplicated(["day", "asset", *keys]).any()
            or not data.groupby(["day", "asset"]).size().eq(97).all()
            or not np.isfinite(data[scores].to_numpy()).all()):
        raise ValueError("Expected a consistent 39-asset, 22-session structural report")
    # Match the panel estimator in structure_report, including its mixed-side veto.
    pool = data[data.setting.ne("price_levels") & data["mode"].isin(["filter","guarded"])]
    daily = pool.groupby(["day", *keys])[scores].mean()

    def estimate(days):
        part = pool[pool.day.isin(days)]
        means = part.groupby([*keys, "asset"])[scores].mean().groupby(keys).mean()
        return means[part.groupby(keys).mixed.max().eq(0)]

    rows = []
    for strategy in ("rolling", "expanding"):
        for i, day in enumerate(dates[12:]):
            history = estimate(dates[i if strategy == "rolling" else 0:i+10])
            validation = estimate(dates[i+10:i+12])
            for objective in scores:
                table = pd.DataFrame(dict(history=history[objective],
                                          validation=validation[objective])).reset_index()
                table = table[(table.history > 0) & (table.validation > 0)].copy()
                table["score"] = (table.history + table.validation) / 2
                table = table.sort_values(["score", "validation", *keys],
                                          ascending=[False, False, True, True])
                for rule in ("filter", "guarded", "joint"):
                    best = (table if rule == "joint" else table[table["mode"] == rule]).iloc[0]
                    test = daily.loc[(day, best.setting, best["mode"])]
                    rows.append(dict(strategy=strategy, fold=i+1, day=day, rule=rule,
                                     objective=objective, **best.to_dict(),
                                     test_eval=test.eval_cluster, test_elc=test.quality))
    out.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(out / "folds.csv", index=False)
    results.groupby(["strategy", "rule", "objective", *keys]).agg(
        folds=("day", "size"), mean_eval=("test_eval", "mean"),
        mean_elc=("test_elc", "mean")).to_csv(out / "choices.csv")
    tests = []
    for strategy, frame in results[results.objective == "eval_cluster"].groupby("strategy"):
        by_day = frame.pivot(index="day", columns="rule", values="test_eval")
        for left, right in combinations(["guarded", "filter"], 2):
            tests.append(dict(strategy=strategy, left=left, right=right,
                              **paired(by_day[left] - by_day[right])))
    adjust(tests).to_csv(out / "paired_eval.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    analyze(args.source, args.out)
