"""Recompute the October panel using only the 32 current models, optionally replacing two assets."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cluster_full import GRID
from eval_persistence import persistence, export
from cluster_walk_forward import daily_scores
from tick_recovery import ASSETS


def evaluation_table(fixed,out):
    """Descriptive product of matched test means, never a selection input."""
    fixed=fixed.copy()
    fixed["eval_raw"]=fixed.quality*(1-fixed.raw_overlap)
    export(persistence(fixed,"raw_overlap",False),out,"eval_available",False)
    fixed.to_csv(out/"metrics.csv")
    fixed.sort_values("eval_raw",ascending=False).to_csv(out/"ranked_eval.csv")
    fields=[("quality","ELC"),("eval_raw","Eval"),("coverage","Volume"),("span","Span"),("zones","Zones"),
            ("both_sides","Both"),("raw_overlap","Overlap"),("silhouette","Silhouette"),
            ("future_elc_1m","ELC +1"),("future_elc","ELC +5"),("future_elc_15m","ELC +15")]
    table=["| Configuration | "+" | ".join(label for _,label in fields)+" |",
           "|---|"+"---:|"*len(fields)]
    for name,row in fixed.iterrows():
        vals=[f"{row[k]:.3f}" if k=="silhouette" else f"{row[k]:.2f}" if k=="zones" else f"{row[k]*100:.2f}" for k,_ in fields]
        table.append("| "+name+" | "+" | ".join(vals)+" |")
    try:
        from eval_ranking import render
        render(out/"ranked_eval.csv","October 2023   /   Ranked by raw snapshot-adjusted Eval")
    except ImportError:
        print("Rendering skipped. Run eval_ranking.py locally with matplotlib.")
    else:
        table[:0]=["# Ranking by adjusted score","","![All 32 settings ranked by Eval](eval_ranking.png)","","[Vector PDF](eval_ranking.pdf)",""]
    (out/"settings.md").write_text("\n".join(table)+"\n",encoding="utf8")


def evaluate(panel, out):
    panel = panel.loc[panel.setting != "legacy"].drop(columns=["ari"],errors="ignore").copy()
    panel["day"] = pd.to_datetime(panel.day)
    dates = pd.DatetimeIndex(sorted(panel.day.unique()))
    registry = pd.read_csv(Path(__file__).resolve().parents[2]/"data/assets.csv").ISIN
    assert set(panel.asset)==set(registry) and set(panel.setting)==GRID-{"legacy"}
    assert len(dates)==22 and not panel.duplicated(["day","asset","setting"]).any()
    groups = panel.groupby(["day","asset"])
    assert groups.size().eq(32).all() and groups.minutes.nunique().eq(1).all()
    out.mkdir(parents=True,exist_ok=True)
    panel.to_csv(out/"daily.csv",index=False)
    minutes = groups.minutes.first().unstack("day",fill_value=0)
    minutes.to_csv(out/"usable_minutes.csv")
    test = panel[panel.day.isin(dates[12:])]
    fixed = test.groupby(["day","setting"]).mean(numeric_only=True).groupby("setting").mean()
    evaluation_table(fixed,out)
    test.groupby(["asset","setting"]).mean(numeric_only=True).to_csv(out/"by_asset.csv")

    def means(idx):
        data=panel[panel.day.isin(idx)]
        block=data.groupby(["asset","setting"])[["quality","raw_overlap"]].mean().groupby("setting").mean()
        block["mixed"]=data.groupby("setting").mixed.max()
        block["missing"]=data.raw_overlap.isna().groupby(data.setting).any()
        return block

    records=[]
    for mode in ("expanding","rolling"):
        for i,day in enumerate(dates[12:]):
            h=means(dates[0 if mode=="expanding" else i:10+i])
            v=means(dates[10+i:12+i])
            scores=pd.DataFrame(dict(score=(h.quality+v.quality)/2,validation=v.quality))
            for cap in [None,0,.01,.05]:
                valid=(h.quality>0)&(v.quality>0)&(h.mixed==0)&(v.mixed==0)
                if cap is not None:
                    valid &= ~h.missing & ~v.missing & (h.raw_overlap<=cap)&(v.raw_overlap<=cap)
                candidates=scores[valid].sort_values(["score","validation","setting"],ascending=[False,False,True])
                rule="ELC" if cap is None else f"overlap_{cap:.0%}"
                row=dict(strategy=mode,fold=i+1,day=day,rule=rule,eligible=len(candidates))
                if len(candidates):
                    name=candidates.index[0]
                    data=test[(test.day==day)&(test.setting==name)]
                    row.update(setting=name,selection_score=candidates.score.iloc[0],
                               **data.mean(numeric_only=True).to_dict())
                records.append(row)
    choices=pd.DataFrame(records)
    choices.to_csv(out/"folds.csv",index=False)
    summary=choices.groupby(["rule","strategy"])
    report=summary.mean(numeric_only=True).drop(columns="fold")
    report["feasible_folds"]=summary.setting.count()
    report["eval_raw"]=report.quality*(1-report.raw_overlap)
    report.to_csv(out/"comparison.csv")
    print("Test assets",test.asset.nunique(),"asset-days",test.groupby(["asset","day"]).ngroups)
    print(choices.groupby(["strategy","rule","setting"]).size())
    print(report[["quality","raw_overlap","feasible_folds"]])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("daily",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--replace-books",type=Path)
    args=parser.parse_args()
    panel=pd.read_csv(args.daily)
    if args.replace_books:
        panel=panel[~panel.asset.isin(ASSETS)]
        for isin in ASSETS:
            folder=args.replace_books/isin
            info=json.loads((folder/"complete.json").read_text())
            if info["protocol"].get("grid_version")!="rts11_band5_v1" or not info["source"].startswith(isin+"_"):
                raise ValueError(f"Unexpected worker result for {isin}")
            data=pd.read_csv(folder/"snapshots.csv",usecols=lambda k:k!="intervals")
            if not data.source.eq(info["source"]).all() or set(data.setting)!=GRID-{"legacy"}:
                raise ValueError("Recovery source or grid mismatch")
            update=daily_scores(data).assign(asset=isin)
            print(isin,info,"sessions",update.day.nunique())
            if not (update.day>=pd.Timestamp("2023-10-18")).any():
                raise ValueError(f"No restored test observations for {isin}")
            panel=pd.concat([panel,update],ignore_index=True)
    evaluate(panel,args.output)


if __name__=="__main__":
    main()
