"""Read finished CSVs or committed checkpoint pairs without touching active workers."""
import argparse
from datetime import datetime
from pathlib import Path
import re

import pandas as pd

from cluster_full import GRID
from cluster_report import write_report
from cluster_walk_forward import daily_scores, check_protocol


def resolve_root(job, project):
    # A resumed job writes to the original array folder. Its log names that root.
    roots = set()
    for log in project.glob(f"LOB_compare_{job}_*.out"):
        with log.open(errors="replace") as stream:
            match = re.search(r"results/cluster_comparison/slurm_(\d+)/full_33/", stream.read(4096))
            if match:
                roots.add(int(match[1]))
    if len(roots) > 1:
        raise ValueError("Conflicting array roots in worker logs")
    return project / "results/cluster_comparison" / f"slurm_{next(iter(roots), job)}" / "full_33"


def sources(folder):
    if (folder / "complete.json").exists():
        return "finished", [(folder / "snapshots.csv", folder / "skipped.csv")]
    pairs = []
    for part in sorted((folder / "chunks").glob("*.csv")):
        if part.stem.isdigit():
            skips = part.with_suffix(".skipped.csv")
            if skips.is_file():
                pairs.append((part, skips))
    return "partial", pairs


def summarize(root, through):
    cutoff = pd.Timestamp(through).normalize() + pd.Timedelta(days=1)
    # Freeze file choices before reading. Workers atomically publish each CSV.
    inputs = [(cfg.parent, *sources(cfg.parent)) for cfg in sorted(root.glob("*/config.json"))]
    check_protocol(folder for folder, _, pairs in inputs if pairs)
    audit, panel, counts = [], [], []
    for folder, state, pairs in inputs:
        frames, skipped = [], 0
        for data, omissions in pairs:
            frame = pd.read_csv(data, usecols=lambda name: name != "intervals", parse_dates=["minute"])
            skip = pd.read_csv(omissions, parse_dates=["minute"])
            if not skip.empty:
                skipped += int((skip.minute < cutoff).sum())
            if not frame.empty:
                frame = frame.loc[frame.minute < cutoff]
                if not frame.empty:
                    frames.append(frame)
        if not frames:
            continue
        frame = pd.concat(frames, ignore_index=True)
        if set(frame.setting) != GRID or frame.source.nunique() != 1:
            raise ValueError(f"Unexpected grid or source in {folder}")
        asset = frame.source.iloc[0].split("_")[0]
        daily = daily_scores(frame).assign(asset=asset)
        panel.append(daily)
        counts.append(frame.groupby(["setting", "fit_status"]).size().rename("rows")
                      .reset_index().assign(asset=asset))
        audit.append(dict(asset=asset, state=state, minutes=frame.minute.nunique(),
                          skipped=skipped, sessions=daily.day.nunique(), first=frame.minute.min(),
                          last=frame.minute.max()))
    if not panel:
        raise ValueError(f"No completed checkpoint pairs through {through} in {root}. "
                         "Check the array ID and wait for the first 100 snapshots.")
    panel = pd.concat(panel, ignore_index=True)
    if panel.duplicated(["asset", "day", "setting"]).any():
        raise ValueError("Overlapping asset-days detected")
    out = root / datetime.now().strftime("interim_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    audit = pd.DataFrame(audit)
    pd.concat(counts).to_csv(out / "fit_status.csv", index=False)
    panel.to_csv(out / "daily.csv", index=False)
    write_report(out, panel, audit, interim=True)
    print(out / "report.html", flush=True)
    print(audit.to_string(index=False))
    print(pd.read_csv(out / "global_settings.csv")[
        ["setting", "quality", "coverage", "zones", "noise", "both_sides"]].head(10).to_string(index=False))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=int, help="Clustering array ID or original results ID")
    parser.add_argument("--through", required=True, help="Last included day (YYYY-MM-DD)")
    args = parser.parse_args()
    summarize(resolve_root(args.job, Path(__file__).resolve().parents[2]), args.through)
