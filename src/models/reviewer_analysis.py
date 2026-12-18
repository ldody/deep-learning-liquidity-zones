"""Descriptive robustness checks on archived daily results. No model fitting."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from structure_report import paired, adjust

G = "gmm_k10_diag"
ROOT = Path(__file__).resolve().parents[2]


def run(root):
    out = root / "review"
    out.mkdir(exist_ok=True)
    data = pd.read_csv(root/"report/daily.csv")
    days = sorted(data.day.unique())
    keys = ["asset","day"]
    assert len(days)==22 and data.asset.nunique()==39
    assert not data.duplicated(keys+["mode","setting"]).any()
    assert data.groupby(keys).size().eq(97).all() and data.eval_cluster.notna().all()
    test = data[data.day.isin(days[12:])]
    panel = test[test["mode"].isin(["filter","guarded"])]
    pick = panel[(panel.setting==G)&(panel["mode"]=="guarded")].copy()
    assert len(pick)==panel.groupby(keys).ngroups
    lines = ["## Reviewer robustness analysis", "",
        "### Sample and estimand (R1-G3, R2-2.3)", "",
        f"The ten test dates contain {len(pick)} of 390 possible asset-days and {int(pick.minutes.sum()):,} retained asset-minutes. {sum(pick.minutes<481)} observed asset-days have fewer than 481 minutes. The table below describes daily averages for each security. Percentiles therefore describe variation across asset-days, not the distribution of individual zones. Test means weight available assets equally within each date and then dates equally. Counts refer to the two sides together.", ""]
    def table(headers, rows):
        lines.extend(["| "+" | ".join(headers.split("|"))+" |","|"+ "---|"*len(headers.split("|"))])
        for row in rows:
            lines.append("| "+" | ".join(f"{v:.3f}" if isinstance(v,float) else str(v) for v in row)+" |")
        lines.append("")
    def avg(frame,col):
        return frame.groupby("day")[col].mean().mean()
    measures = {"zones":"Retained zones","mean_width":"Width (ticks)","mean_gap":"Gap (ticks)",
        "relative_density":"Relative density","assigned_fill":"Assigned levels per tick",
        "singleton_share":"Single-tick zones (%)","above_ten":"Minutes above ten zones (%)",
        "both_sides":"Minutes with both sides (%)","coverage":"Enclosed volume (%)",
        "span":"Price span (%)","raw_any_nested":"Raw nesting incidence (%)",
        "eligible_any_nested":"Eligible nesting incidence (%)","eligible_any_overlap":"Eligible overlap incidence (%)",
        "quality":"ELC (points)","eval_cluster":"Adjusted Eval (points)"}
    rows=[]
    for k,title in measures.items():
        fac=100 if "%" in title or "points" in title else 1
        x=pick[k]*fac
        rows.append([title,x.count(),avg(pick,k)*fac,x.std(),*x.quantile([.05,.5,.95])])
    table("Guarded diagonal GMM, K=10|N|Test mean|SD|P5|Median|P95",rows)
    lines+=["The SD uses the sample of available asset-day means. Uncovered volume includes rejected candidates and cannot be interpreted as algorithmic noise. Final zones have a one-tick separation requirement on each side. Preselection overlap diagnoses how often that constraint matters.","",
            "### Does clustering outperform simple price levels? (R1-G2, R2-2.1)", "",
            "The single-price rule applies the same concentration and separation criteria to individual ticks. The top-ten sensitivity caps both methods at ten retained intervals in total by assigned volume. It compares ELC because the archive contains no adjusted top-ten score. The cap is a maximum, so realized counts can still differ.", ""]
    comparators={"Guarded GMM":(G,"guarded"),"Filter GMM":(G,"filter"),
        "Guarded K-Means":("kmeans_k10","guarded"),"Single prices":("price_levels","filter")}
    frames={name:panel[(panel.setting==s)&(panel["mode"]==m)] for name,(s,m) in comparators.items()}
    table("Rule|Zones|Volume %|Span %|Eval|ELC|Top-ten ELC|Top-ten coverage %",
          [[name,avg(f,"zones"),*[100*avg(f,k) for k in ["coverage","span","eval_cluster","quality","top10_quality","top10_coverage"]]] for name,f in frames.items()])
    single=frames["Single prices"]
    cap=(pick.set_index(keys).top10_quality-single.set_index(keys).top10_quality)*100
    free=(pick.set_index(keys).quality-single.set_index(keys).quality)*100
    lines += [f"Guarded GMM minus single prices averaged {free.groupby('day').mean().mean():+.3f} ELC points without a cap and {cap.groupby('day').mean().mean():+.3f} points at the ten-interval cap. At that cap GMM led on {(cap.groupby('day').mean()>0).sum()} of ten dates and {(cap.groupby('asset').mean()>0).sum()} of {pick.asset.nunique()} assets. The cap was examined after reviewing the unrestricted results. Treat this as a sensitivity analysis. Neither comparison measures execution performance.", ""]
    lines+=["### Persistence of the original intervals (R2-2.4)","",
        "Freeze the detected boundaries and remeasure concentration at the same prices. Each row uses minutes with all three future measurements available. Report ELC in points and the relative change from the matched initial ELC. This measures displayed liquidity remaining in a price range. It cannot identify the same orders, price contact or execution.",""]
    rows=[]
    for name,f in frames.items():
        x=np.array([100*avg(f,k) for k in ["common_quality","common_elc_1m","common_elc_5m","common_elc_15m"]])
        rows.append([name,100*avg(f,"common_available"),*x,*((x[1:]/x[0]-1)*100)])
    table("Rule|Available %|Initial|+1|+5|+15|Change 1 %|Change 5 %|Change 15 %",rows)
    lines+=["### Sensitivity to missing observations and influential assets (R1-1.4)",""]
    scores=panel.pivot(index=["day","asset"],columns=["setting","mode"],values="eval_cluster")*100
    scores=scores.drop(columns="price_levels",level=0)
    balanced=pick.groupby("asset").size().loc[lambda x:x==10].index
    full=pick[pick.minutes==481].set_index(["day","asset"]).index
    rows=[]
    for title,f in [("Available",scores),("All ten dates",scores[scores.index.get_level_values(1).isin(balanced)]),("481 minutes",scores.loc[full])]:
        v=f.groupby(level=0).mean().mean().sort_values(ascending=False)
        rows.append([title,len(f),f.index.get_level_values(1).nunique(),"/".join(v.index[0]),v.iloc[0],v.iloc[0]-v.iloc[1]])
    table("Sample|Asset-days|Assets|Leader|Eval|Gap to second (pp)",rows)
    for i,unit in enumerate(["date","asset"]):
        winners=[scores.drop(index=a,level=i).groupby(level=0).mean().mean().idxmax() for a in scores.index.levels[i]]
        lines+=[f"Guarded GMM led in {winners.count((G,'guarded'))} of {len(winners)} leave-one-{unit}-out comparisons. These checks hold configurations fixed and measure ranking sensitivity.", ""]
    lines+=["### Paired uncertainty (R1-1.4, R2-2.3, R2-2.4)","",
        "Differences below subtract each comparator from Guarded GMM on matched asset-days. Average across assets within date. Resample five adjacent two-session blocks with replacement 20,000 times (seed 42) for descriptive percentile intervals. The sign-flip tests use ten dates and five blocks respectively. Holm adjustment spans these three exploratory comparisons only. Selection used the same panel, so these intervals omit selection uncertainty. Five blocks yield a minimum two-sided p of 0.0625.",""]
    rng=np.random.default_rng(42)
    ix=rng.integers(0,5,(20000,5))
    tests=[]
    base=pick.set_index(keys).eval_cluster
    for name,f in list(frames.items())[1:]:
        diff=(base-f.set_index(keys).eval_cluster).dropna()
        daily=diff.groupby("day").mean().sort_index()
        lo,hi=np.percentile(daily.to_numpy().reshape(5,2).mean(1)[ix].mean(1)*100,[2.5,97.5])
        tests.append(dict(name=name,lo=lo,hi=hi,asset_wins=int((diff.groupby("asset").mean()>0).sum()),**paired(daily)))
    stats=adjust(tests)
    stats.to_csv(out/"paired.csv",index=False)
    table("Comparator|Gain pp|Lower 95%|Upper 95%|Assets won|Days won|Holm p|Block Holm p",
          stats[["name","mean_pp","lo","hi","asset_wins","wins","p_holm","block_p_holm"]].values)
    lines+=["### Market conditions (R1-1.4, R2-2.5)","",
        "For each security, split days at the median of its first ten sessions. Realized volatility is the square root of summed squared within-day log close changes. Volume sums traded volume. Use bars stamped 09:00 through 17:00 local time, excluding overnight returns. Regimes use the full day and serve only as retrospective descriptions. The daily OHLCV window can include minutes absent from the book sample. Differences can reflect sample composition.",""]
    market=[]
    for a in pd.read_csv(ROOT/"data/assets.csv").itertuples():
        b=pd.read_csv(ROOT/f"data/raw/OHLCV/{a.RIC}_OHLCV.csv",index_col="Local Time",parse_dates=True).sort_index().between_time("09:00","17:00")
        for day,g in b.groupby(b.index.strftime("%Y-%m-%d")):
            if day in days:
                market.append(dict(asset=a.ISIN,day=day,volatility=np.sqrt(np.log(g.Close.dropna()).diff().pow(2).sum()),volume=g.Volume.sum()))
    market=pd.DataFrame(market)
    joined=pick.merge(market,on=keys,validate="one_to_one",how="left")
    rows=[]
    for k in ["volatility","volume"]:
        cutoff=market[market.day.isin(days[:10])].groupby("asset")[k].median()
        assert joined[k].notna().all() and joined.asset.map(cutoff).notna().all()
        joined[k+"_high"]=joined[k]>joined.asset.map(cutoff)
        for high,f in joined.groupby(k+"_high"):
            rows.append([k, "Above" if high else "At or below",len(f),avg(f,"zones"),avg(f,"mean_width"),100*avg(f,"coverage"),100*avg(f,"eval_cluster")])
    table("Variable|Training median|Asset-days|Zones|Width|Volume %|Eval",rows)
    joined.to_csv(out/"asset_days.csv",index=False)
    lines+=["### Interpretation and remaining evidence","",
        "Price enters the partition itself. A one-way ANOVA on those prices is descriptive and cannot independently establish economic validity. The Filter versus Guarded comparison isolates postprocessing for the same assignments. It provides no evidence about removing smoothing, peak amplification or volume weighting. Those inputs were held fixed.","",
        "GMM is a provisional representation for compact zone reconstruction. The single-price benchmark belongs in the main results. Report any advantage in compactness alongside the cost in concentration. Avoid claims about causal attraction, fills, transaction costs or markets beyond this October panel.","",
        "The daily archive lacks the side, time and boundaries of individual guarded intervals. A credible reach study requires these records. Freeze each interval, measure distance to its nearest boundary, exclude intervals containing the starting price, use future bars only and censor incomplete follow-up. Compare with non-zone intervals at other times matched on asset, side, distance, width, volatility, spread and time of day. Report bid and ask separately and repeat with spaced detections. A bar intersecting a zone does not establish a trade inside it.","",
        "[Asset-day data](asset_days.csv) | [Paired tests](paired.csv)"]
    lines+=["","### Reproduction and additional data needed","",
        "Run the following from the repository root. The local analysis reads report/daily.csv and OHLCV files. Replace the directory with the extracted corrected report parent when available. It writes review/REVIEW.md and updates only the reviewer section of an existing CLUSTERING_RESULTS.md. Regenerate the main ranking and fold tables separately for the new panel.","",
        "```bash","python -B src/models/reviewer_analysis.py results/structure_120730","```","",
        "After the corrected report is complete, run the optional export on the server from the project root.","",
        "```bash","bash slurm/export_guarded.bash","```","",
        "The export reads archived gmm_k10_diag memberships and book observations for 39 assets. It applies guarded postprocessing without fitting a model. It checks daily counts, ELC and adjusted Eval against each corrected summary. After successful verification the dependent job packs guarded_ARRAYID.tar.gz with the corrected report and per-asset minute and interval files. The output contains actual book timestamps, tick distances, interval bounds, side, volume, density, spread, local book imbalance and future ELC weighted by the original unaffected share. Use only common, within-session observations for matched persistence. Check candle timestamp convention and event timing before the reach analysis. The export alone does not estimate reach probabilities.","",
        "For reach analysis use the first subsequent bar whose low is at or below the upper boundary and whose high is at or above the lower boundary. Distinguish jumps over the entire interval from intersections. Use 15 minutes as a proposed primary horizon with 1, 5, 30 and 60 minutes as sensitivities. Give a fixed-horizon non-hit a zero only when follow-up is complete. Report numbers at risk for time-to-event curves. Avoid treating repeated detections of a persistent zone as independent events. Report matched differences, uncertainty by date, and sensitivity to five- and fifteen-minute spacing. These analyses remain pending."]
    text="\n".join(lines)+"\n"
    (out/"REVIEW.md").write_text(text,encoding="utf8")
    doc=root/"CLUSTERING_RESULTS.md"
    if doc.exists():
        previous=doc.read_text(encoding="utf8").split("## Reviewer robustness analysis")[0]
        doc.write_text(previous.rstrip()+"\n\n"+text.replace("](asset_days","](review/asset_days").replace("](paired","](review/paired"),encoding="utf8")


if __name__=="__main__":
    run(Path(sys.argv[1]))
