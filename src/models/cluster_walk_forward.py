"""Select snapshot clustering settings using past sessions only."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from walk_forward import folds


def daily_scores(frame):
    frame = frame.copy()
    frame["minute"] = pd.to_datetime(frame.minute, errors="raise")
    if frame.empty or frame.minute.isna().any() or frame.setting.isna().any():
        raise ValueError("Missing observations, times or settings")
    if frame.duplicated(["minute", "setting"]).any():
        raise ValueError("Duplicate minute and setting")
    if not frame.groupby("minute").size().eq(frame.setting.nunique()).all():
        raise ValueError("Incomplete candidate grid")
    if not frame.volume_coverage.between(0, 1.000001).all():
        raise ValueError("Invalid volume coverage")
    frame["day"] = frame.minute.dt.normalize()
    frame["both_sides"] = frame.sides_scored.eq(2)
    frame["mixed_minute"] = frame.mixed_side_zones.gt(0)
    frame["silhouette_both"] = frame.within_side_silhouette.where(frame.both_sides)
    if "agreement_with_legacy" not in frame:
        frame["agreement_with_legacy"] = np.nan
    silhouette = frame.within_side_silhouette
    if not silhouette[frame.both_sides].between(-1, 1).all():
        raise ValueError("Invalid two-sided silhouette")
    # Score all minutes, including those where the partition collapses.
    frame["quality"] = (frame.volume_coverage * silhouette.clip(lower=0)).where(
        frame.both_sides & frame.mixed_side_zones.eq(0), 0.)
    if "fit_status" in frame:
        frame.loc[~frame.fit_status.isin(["ok", "reused"]), "quality"] = 0.
    extras = {}
    if "elc" in frame:
        if not frame.elc.between(-1, 1).all() or not np.allclose(frame.elc, frame.enclosed-frame.span):
            raise ValueError("Invalid liquidity scores")
        frame["statistical"] = frame.quality
        frame["quality"] = frame.elc
        frame["background"] = 1-frame.enclosed
        frame["raw_zones"] = frame.zones
        frame["raw_coverage"] = frame.volume_coverage
        frame["zones"] = frame.retained
        frame["volume_coverage"] = frame.enclosed
        frame["both_sides"] = frame.two_sides
        extras = {key: (key, "mean") for key in (
            "span", "background", "future_elc", "future_volume", "future_available",
            "overlap_pairs", "raw_zones", "raw_coverage", "statistical")}
        extras.update({k: (k, "mean") for k in frame if k.startswith(("sensitivity_", "future_", "level_"))
                       or k in ("level_elc", "top10_elc", "top10_count", "raw_overlap")})
    return frame.groupby(["day", "setting"]).agg(
        quality=("quality", "mean"), coverage=("volume_coverage", "mean"),
        zones=("zones", "mean"), noise=("noise_fraction", "mean"),
        both_sides=("both_sides", "mean"), mixed=("mixed_side_zones", "max"),
        mixed_rate=("mixed_minute", "mean"), ari=("agreement_with_legacy", "mean"),
        silhouette=("silhouette_both", "mean"),
        minutes=("minute", "size"), **extras).reset_index()


def check_protocol(folders):
    versions = set()
    for folder in folders:
        cfg = folder / "config.json"
        config = json.loads(cfg.read_text()) if cfg.exists() else {}
        rules = [config.get(k) for k in ("protocol","starts","stride","start","end","limit","per_day")]
        versions.add(json.dumps(rules, sort_keys=True))
    if len(versions) > 1:
        raise ValueError("Incompatible scoring protocols. Use separate runs.")


def load_panel(root, expected=None):
    files = sorted(root.glob("*/snapshots.csv"))
    if (root / "snapshots.csv").exists():
        files = [root / "snapshots.csv"]
    if not files or (expected is not None and len(files) != expected):
        raise ValueError(f"Found {len(files)} completed files, expected {expected or 'at least one'}")
    check_protocol(path.parent for path in files)
    panel, audit = [], []
    grid = None
    for path in files:
        frame = pd.read_csv(path, usecols=lambda name: name != "intervals")
        if frame.source.nunique() != 1:
            raise ValueError(f"Expected one asset in {path}")
        settings = set(frame.setting)
        if grid is not None and settings != grid:
            raise ValueError("Candidate grids differ across files")
        grid = settings
        daily = daily_scores(frame)
        daily["asset"] = frame.source.iloc[0].split("_")[0]
        skips = path.with_name("skipped.csv")
        audit.append(dict(asset=daily.asset.iloc[0], source=frame.source.iloc[0],
                          task=path.parent.name, minutes=frame.minute.nunique(),
                          skipped=len(pd.read_csv(skips)) if skips.exists() else np.nan,
                          sessions=daily.day.nunique(), first=daily.day.min(), last=daily.day.max()))
        panel.append(daily)
    if len({"span" in part for part in panel}) > 1:
        raise ValueError("Mixed scoring schemes")
    panel = pd.concat(panel, ignore_index=True)
    if panel.duplicated(["asset", "day", "setting"]).any():
        raise ValueError("Overlapping input files for one asset")
    panel.attrs["audit"] = audit
    return panel


def rank(history, validation):
    def aggregate(part):
        # Equal weight per asset, then per available day within asset.
        return part.groupby(["asset", "setting"]).quality.mean().groupby("setting").mean()
    table = pd.DataFrame({"history": aggregate(history), "validation": aggregate(validation)})
    table["score"] = (table.history + table.validation) / 2
    table["mixed"] = pd.concat([history, validation]).groupby("setting").mixed.max()
    table["eligible"] = (table.mixed == 0) & (table.validation > 0) & (table.history > 0)
    return table.reset_index().sort_values(["eligible", "score", "validation", "setting"],
                                           ascending=[False, False, False, True])


def evaluate(panel, train=10, valid=2):
    calendar = pd.DatetimeIndex(panel.day.unique()).sort_values()
    selections, tests, rankings = [], [], []
    if len(calendar) < train + valid + 1:
        raise ValueError(f"Need at least {train + valid + 1} sessions, found {len(calendar)}")
    for mode in ("expanding", "rolling"):
        for number, (h, v, t) in enumerate(folds(calendar, train, valid, 1, mode == "rolling"), 1):
            ranking = rank(panel[panel.day.isin(calendar[h])], panel[panel.day.isin(calendar[v])])
            if not ranking.iloc[0].eligible:
                raise ValueError(f"No eligible candidate for {mode} fold {number}")
            winner = ranking.iloc[0].setting
            selections.append(dict(strategy=mode, fold=number, setting=winner,
                                   history_start=calendar[h[0]], history_end=calendar[h[-1]],
                                   history_sessions=len(h), validation_start=calendar[v[0]],
                                   validation_end=calendar[v[-1]], test_start=calendar[t[0]],
                                   test_end=calendar[t[-1]], selection_score=ranking.iloc[0].score))
            rankings.append(ranking.assign(strategy=mode, fold=number))
            test = panel[panel.day.isin(calendar[t]) & panel.setting.eq(winner)]
            tests.append(test.assign(strategy=mode, fold=number))
    return pd.DataFrame(selections), pd.concat(tests, ignore_index=True), pd.concat(rankings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--expected-files", type=int)
    parser.add_argument("--train", type=int, default=10)
    parser.add_argument("--valid", type=int, default=2)
    parser.add_argument("--full-grid", action="store_true", help="Require the complete 33-setting subdirectory")
    parser.add_argument("--descriptive-only", action="store_true", help="Report available snapshots without selecting folds")
    args = parser.parse_args()
    if args.full_grid:
        args.root = args.root / "full_33"
        if any(not path.with_name("complete.json").exists() for path in args.root.glob("*/snapshots.csv")):
            raise ValueError("Unfinished worker output")
    panel = load_panel(args.root, args.expected_files)
    if args.full_grid:
        from cluster_full import GRID
        if set(panel.setting) != GRID:
            raise ValueError("Expected every full-grid setting")
    audit = pd.DataFrame(panel.attrs.pop("audit"))
    if not args.descriptive_only:
        selections, tests, rankings = evaluate(panel, args.train, args.valid)
    out = args.root / datetime.now().strftime("walk_forward_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    from cluster_report import write_report
    panel.to_csv(out / "daily.csv", index=False)
    if args.descriptive_only:
        write_report(out, panel, audit, expected=args.expected_files)
        print(out / "report.html")
        return
    for name, frame in [("selections", selections),
                        ("test_by_asset", tests), ("rankings", rankings)]:
        frame.to_csv(out / f"{name}.csv", index=False)
    summary = tests.groupby(["strategy", "day"])[
        ["quality", "coverage", "zones", "noise", "both_sides"]].mean().groupby("strategy").mean()
    summary["test_sessions"] = tests.groupby("strategy").day.nunique()
    summary["folds"] = selections.groupby("strategy").size()
    summary.to_csv(out / "summary.csv")
    write_report(out, panel, audit, selections, tests, args.expected_files)
    print(out / "report.html")
    print(out, summary, sep="\n")


if __name__ == "__main__":
    main()
