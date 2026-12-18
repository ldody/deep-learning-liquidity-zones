"""Retrospective overlap constraints using archived asset-day means. No model refits."""
from pathlib import Path
import tarfile
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[2]
out = root / "results/manuscript_120655"
out.mkdir(exist_ok=True, parents=True)
with tarfile.open(root / "clustering_final_results_120655.tar.gz") as archive:
    daily = pd.read_csv(archive.extractfile("./daily.csv"))
    splits = pd.read_csv(archive.extractfile("./selections.csv"))
    reference = pd.read_csv(archive.extractfile("./rankings.csv"))

def block(start, end):
    part = daily[daily.day.between(start,end)]
    means = part.groupby(["setting","asset"])[["quality","raw_overlap"]].mean().groupby("setting").mean()
    means["mixed"] = part.groupby("setting").mixed.max()
    means["missing"] = part.raw_overlap.isna().groupby(part.setting).any()
    return means

rows = []
for fold in splits.itertuples():
    h = block(fold.history_start, fold.history_end)
    v = block(fold.validation_start, fold.validation_end)
    assert fold.history_end < fold.validation_start <= fold.validation_end < fold.test_start
    tab = pd.DataFrame(dict(score=(h.quality+v.quality)/2,validation=v.quality,
                            history_overlap=h.raw_overlap,validation_overlap=v.raw_overlap))
    ok = (h.quality>0)&(v.quality>0)&(h.mixed==0)&(v.mixed==0)
    ref = reference[(reference.strategy==fold.strategy)&(reference.fold==fold.fold)].set_index("setting")
    assert np.allclose(tab.score,ref.loc[tab.index,"score"]) and ok.eq(ref.loc[tab.index,"eligible"]).all()
    for rule,cap in [("original",None),("zero",0),("one_pct",.01),("five_pct",.05)]:
        eligible = ok.copy()
        if cap is not None:
            eligible &= ~h.missing & ~v.missing & (h.raw_overlap<=cap) & (v.raw_overlap<=cap)
        ordered = tab[eligible].sort_values(["score","validation","setting"],ascending=[False,False,True])
        if ordered.empty:
            raise ValueError(f"No feasible setting for {rule} in {fold.strategy} fold {fold.fold}")
        winner = ordered.index[0]
        if cap is None:
            assert winner==fold.setting
        test = daily[(daily.setting==winner)&(daily.day==fold.test_start)]
        measures = test[["quality","raw_overlap","overlap_pairs","silhouette","coverage","span","zones","both_sides","future_elc_1m","future_elc","future_elc_15m"]].mean()
        rows.append(dict(rule=rule,strategy=fold.strategy,fold=fold.fold,day=fold.test_start,
                         eligible=len(ordered),setting=winner,**ordered.iloc[0],**measures))
detail=pd.DataFrame(rows)
detail.to_csv(out/"overlap_folds.csv",index=False)
summary=detail.groupby(["rule","strategy"]).mean(numeric_only=True).drop(columns="fold")
summary.to_csv(out/"overlap_comparison.csv")
print(detail.groupby(["rule","strategy","setting"]).size())
print(summary[["eligible","quality","raw_overlap","silhouette","coverage","zones","both_sides","future_elc"]].round(5).to_string())
