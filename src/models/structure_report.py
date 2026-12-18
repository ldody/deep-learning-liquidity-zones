"""Date-paired exploratory inference on the common October test dates."""
import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from eval_persistence import persistence, export


def sign_p(x):
    x=np.asarray(x,float)
    signs=np.array(list(product([-1,1],repeat=len(x))))
    return float(np.mean(np.abs(signs@x)>=abs(x.sum())-1e-12))


def paired(diff):
    if len(diff)!=10 or not np.isfinite(diff).all():
        return dict(days=len(diff.dropna()),p=np.nan,block_p=np.nan)
    x=diff.to_numpy()*100
    return dict(days=10,mean_pp=x.mean(),median_pp=np.median(x),sd_pp=x.std(ddof=1),
                min_pp=x.min(),max_pp=x.max(),wins=int((x>1e-10).sum()),p=sign_p(x),
                block_p=sign_p(x.reshape(5,2).mean(axis=1)))


def adjust(rows):
    data=pd.DataFrame(rows)
    for col in ["p","block_p"]:
        order=data[col].sort_values().index
        data.loc[order,col+"_holm"]=np.minimum(1,np.maximum.accumulate(
            data.loc[order,col].to_numpy()*np.arange(len(data),0,-1)))
    return data


def compare_fixed(frame,metrics,folder):
    for key in metrics:
        scores=frame.pivot(index=["day","asset"],columns="setting",values=key)
        rows=[]
        for a,b in combinations(scores.columns,2):
            diff=(scores[a]-scores[b]).groupby("day").mean()
            rows.append(dict(left=a,right=b,**paired(diff)))
        adjust(rows).to_csv(folder/f"pairs_{key}.csv",index=False)


def analyze(data,out):
    out.mkdir(parents=True,exist_ok=True)
    days=sorted(data.day.unique())
    if len(days)!=22:
        raise ValueError("Expected 22 sessions")
    test=data[data.day.isin(days[12:])]
    if "mode" not in data:
        compare_fixed(test,["quality","future_elc","raw_overlap","coverage"],out)
        return
    if test.duplicated(["asset","day","mode","setting"]).any():
        raise ValueError("Duplicate result files")
    if not data.groupby(["day","asset"]).size().eq(97).all():
        raise ValueError("Incomplete settings")
    if "eval_cluster" in data and data.eval_cluster.isna().any():
        raise ValueError("Mixed replay versions. Use one worker version for all assets.")
    data.to_csv(out/"daily.csv",index=False)
    block=test.groupby(["day","setting","mode"]).mean(numeric_only=True)
    summary=block.groupby(["setting","mode"]).mean()
    totals=test.groupby(["setting","mode"]).sum(numeric_only=True)
    for prefix in ("raw_","candidate_","eligible_"):
        for key in ["children","count","nested_pairs","partial_pairs","adjacent_pairs","pairs"]:
            summary[prefix+key+"_total"]=totals[prefix+key+"_total"]
        summary[prefix+"pooled_child_share"]=totals[prefix+"children_total"]/totals[prefix+"count_total"].replace(0,np.nan)
        summary[prefix+"pooled_nested_pair_share"]=totals[prefix+"nested_pairs_total"]/totals[prefix+"pairs_total"].replace(0,np.nan)
    for key in ["valid_minutes","minutes"]:
        summary[key]=totals[key]
    # Score the test means after aggregation, keeping the training objectives intact.
    summary["eval_raw"]=summary.quality*(1-summary.raw_any_overlap)
    summary["eval_eligible"]=summary.quality*(1-summary.eligible_any_overlap)
    if "common_quality" in summary:
        for stage in ("raw","eligible"):
            curve=persistence(summary,"common_"+stage,True)
            export(curve,out,"eval_"+stage,True)
    summary.to_csv(out/"metrics.csv")
    test.groupby(["asset","setting","mode"]).mean(numeric_only=True).drop(
        columns=[c for c in summary if c.endswith("_total")]+["minutes","valid_minutes"]).to_csv(out/"assets.csv")
    fixed=test[test.setting!="price_levels"]
    for mode in ("filter","merge","guarded"):
        folder=out/mode
        folder.mkdir(exist_ok=True)
        compare_fixed(fixed[fixed["mode"]==mode],["quality","elc_5m","eligible_any_conflict"],folder)
    rows=[]
    for key in ["quality","top10_quality","elc_5m","coverage","eligible_any_conflict","both_sides"]:
        wide=fixed.pivot(index=["day","asset","setting"],columns="mode",values=key)
        for method in ("merge","guarded"):
            diffs=(wide[method]-wide["filter"]).groupby(["day","setting"]).mean().unstack()
            for name in diffs:
                rows.append(dict(method=method,metric=key,setting=name,**paired(diffs[name])))
    adjust(rows).to_csv(out/"paired_merge.csv",index=False)
    # Fit choices using the same historical/validation weighting as the original experiment.
    pool=data[data.setting!="price_levels"]
    def avg(dates):
        part=pool[pool.day.isin(dates)]
        scores=part.groupby(["setting","mode","asset"])[["quality","strict_elc","top10_quality"]].mean().groupby(["setting","mode"]).mean()
        return scores[part.groupby(["setting","mode"]).mixed.max().eq(0)]
    selected=[]
    for strategy in ["expanding","rolling"]:
        for i,day in enumerate(days[12:]):
            h=avg(days[0 if strategy=="expanding" else i:i+10])
            v=avg(days[i+10:i+12])
            for mode in ("filter","merge","guarded"):
                for key in ["quality","strict_elc","top10_quality"]:
                    table=pd.DataFrame(dict(history=h[key],validation=v[key])).reset_index()
                    table["score"]=(table.history+table.validation)/2
                    table=table[(table["mode"]==mode)&(table.history>0)&(table.validation>0)]
                    if table.empty:
                        raise ValueError(f"No feasible {mode} {key} fold {i+1}")
                    name=table.sort_values(["score","validation","setting"],ascending=[False,False,True]).iloc[0].setting
                    stats=block.loc[(day,name,mode)]
                    selected.append(dict(strategy=strategy,fold=i+1,day=day,mode=mode,objective=key,
                        setting=name,test_score=stats[key],eligible_conflict=stats.eligible_any_conflict))
    pd.DataFrame(selected).to_csv(out/"selections.csv",index=False)
    charts=[]
    has_scores="eval_cluster" in summary and summary.eval_cluster.notna().all()
    if has_scores:
        from eval_ranking import render, comparison
        order=comparison(summary.reset_index())
        ranked=summary.reset_index().merge(order[["setting","rank"]],on="setting")
        ranked=ranked[ranked["mode"].isin(["filter","guarded"])].sort_values(["rank","mode"])
        ranked.rename(columns={"rank":"rank_guarded"}).to_csv(out/"ranked_scores.csv",index=False)
        try:
            render(out/"metrics.csv",f"October 2023   /   {test.asset.nunique()} assets   /   10 test days")
        except ImportError:
            print("Install matplotlib to render ranking figures locally.")
        else:
            charts=["![Filter and Guarded Eval ranked by Guarded](ranking_comparison.png)"]
    show=["raw_any_nested","raw_pooled_child_share","raw_any_partial","raw_any_adjacent",
          "raw_any_overlap","eligible_any_overlap","eligible_any_conflict","zones","quality","eval_raw","eval_eligible","strict_elc","top10_quality","elc_5m"]
    if has_scores:
        show.extend(["eligible_affected_share","eval_cluster"])
    lines=["# Matched test results","", "Adjusted Eval averages minute-level ELC multiplied by the unaffected fraction of eligible clusters before conflict resolution. "
           "Nested children and both participants in partial overlaps count once each. "
           "Charts show percentage points and exclude the single-price benchmark.","", *charts, "", "Fractions except mean zone count. Child share pools distinct children over raw clusters. The secondary eval_raw and eval_eligible columns use mean ELC times one minus mean overlap incidence at the indicated stage. Other rates average dates equally.","",
           "| Model | Rule | "+" | ".join(show)+" |","|---|---|"+"---:|"*len(show)]
    display=ranked.set_index(["setting","mode"]) if has_scores else summary
    for (name,mode),row in display.iterrows():
        lines.append(f"| {name} | {mode} | "+" | ".join(f"{row[k]:.5f}" for k in show)+" |")
    (out/"results.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--expected",type=int)
    args=cli.parse_args()
    files=[args.source] if args.source.is_file() else sorted(args.source.glob("*/daily.csv"))
    panel=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    if args.expected and panel.asset.nunique()!=args.expected:
        raise ValueError("Missing assets")
    analyze(panel,args.out)
