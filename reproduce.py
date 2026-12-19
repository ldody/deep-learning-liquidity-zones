"""Rebuild the paper's H1 and H2 results from the verified guarded export."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parent


def unpack(archive, work, assets):
    required = {"report/daily.csv", "report/metrics.csv"}
    required.update(f"{a}/{k}.parquet" for a in assets for k in ("zones", "minutes"))
    with tarfile.open(archive) as source:
        for item in source:
            name = item.name.removeprefix("./")
            if name not in required or not item.isfile():
                continue
            target = work / name
            target.parent.mkdir(exist_ok=True)
            with source.extractfile(item) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            required.remove(name)
    if required:
        raise ValueError(f"Missing export files: {sorted(required)}")


def run(work, script, *args):
    print(script, flush=True)
    subprocess.run([sys.executable, "-B", ROOT / "src/models" / script, *args],
                   cwd=ROOT, check=True, env=dict(os.environ, MPLCONFIGDIR=str(work/"mpl")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT/"data/guarded.tar.gz")
    args = parser.parse_args()
    registry = pd.read_csv(ROOT/"data/assets.csv")
    if len(registry)!=39 or not registry.ISIN.is_unique or not registry.ISIN.str.fullmatch("[A-Z0-9]{12}").all():
        raise ValueError("Expected 39 unique ISINs")
    for ric in registry.RIC:
        bars = ROOT/"data/raw/OHLCV"/f"{ric}_OHLCV.csv"
        if not bars.is_file():
            raise FileNotFoundError(bars)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        unpack(args.archive, work, registry.ISIN)
        run(work, "reviewer_analysis.py", work)
        run(work, "adjusted_walk_forward.py", work/"report/daily.csv", work/"adjusted_wf")
        run(work, "eval_ranking.py", work/"report/metrics.csv")
        run(work, "zone_attraction.py", work)
        run(work, "zone_joint.py", work)
        run(work, "zone_refresh.py", work)
        run(work, "zone_intensity.py", work)
        run(work, "reach_pairs.py", work)
        run(work, "reach_report.py", work)
        run(work, "conditional_contact.py", work/"reach")
        run(work, "neighbor_report.py", work/"reach")
        run(work, "convergence.py", work/"reach")
        run(work, "combinations.py", work/"reach")
        run(work, "first_passage.py", work/"reach")
        run(work, "passage_grid.py", work/"reach")
        run(work, "path_ranks.py", work/"reach")
        scores = pd.read_csv(work/"report/ranking_comparison.csv")
        if len(scores)!=32 or scores.setting.iloc[0]!="gmm_k10_diag":
            raise ValueError("Unexpected ranking. Review the manuscript before publishing.")
        for pattern in ("*.md", "report/ranking_comparison.*", "review/*", "adjusted_wf/*.csv",
                        "reach/passage_inputs.parquet", "reach/COMBINATIONS.html", "reach/combinations.csv.gz", "reach/passage_combinations.csv.gz", "reach/path_ranks.csv.gz", "reach/*.md", "reach/*.csv", "reach/reach.png", "reach/reach.pdf", "reach/conditional.png", "reach/conditional.pdf"):
            for src in work.glob(pattern):
                dst = ROOT/"results"/src.relative_to(work)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
    print("Reports available in results/")


if __name__=="__main__":
    main()
