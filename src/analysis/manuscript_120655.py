"""Rebuild tables and figures for the October 2023 clustering study from the archived report."""
from pathlib import Path
import tarfile
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
archive = root / "clustering_final_results_120655.tar.gz"
out = root / "results/manuscript_120655"
out.mkdir(exist_ok=True, parents=True)
(out/"sha256.txt").write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+"  "+archive.name)
with tarfile.open(archive) as tar:
    def read(name):
        return pd.read_csv(tar.extractfile("./"+name+".csv"))
    a,d,s,f,g,p = map(read, ["input_audit","daily","selections","fixed_settings_test","global_settings","penalty_curve"])
    (out/"server_report.html").write_bytes(tar.extractfile("./report.html").read())
    matched = read("matched_strategies").set_index("strategy")
    for name in ["persistence","sensitivity","selections","penalty_curve","matched_strategies"]:
        read(name).to_csv(out/(name+".csv"),index=False)

def save(frame, name):
    frame.to_csv(out/(name+".csv"),float_format="%.7f")

ric = pd.read_csv(root/"data/assets.csv").set_index("ISIN").RIC
assert set(a.asset)==set(ric.index) and len(a)==39
assert not d.duplicated(["day","asset","setting"]).any()
cells = d.groupby(["day","asset"])
assert cells.size().eq(33).all() and cells.minutes.nunique().eq(1).all()
assert d.setting.nunique()==33 and np.allclose(d.quality, d.coverage-d.span)
minutes = cells.minutes.first().unstack("day",fill_value=0)
assert minutes.sum(axis=1).eq(a.set_index("asset").minutes).all()
days = minutes.columns
assert len(days)==22 and len(s)==20
test = days[12:]
audit = a.set_index("asset").join(ric)
audit["test_days"] = (minutes[test]>0).sum(axis=1)
audit["test_minutes"] = minutes[test].sum(axis=1)
audit["excluded_pct"] = 100*audit.skipped/(audit.minutes+audit.skipped)
save(audit.sort_values("skipped",ascending=False),"coverage")
save(minutes.rename(index=ric),"minutes_by_date")
winner = "gmm_k10_diag"
assert s.setting.eq(winner).all()
assert set(s.strategy)=={"expanding","rolling"}
# Independently reconstruct the selection for each fold and each coverage restriction.
panels={"Available": minutes.index, "All 22 dates":minutes.index[minutes.min(axis=1)>0],
        "All 10582 minutes":minutes.index[minutes.min(axis=1)==481]}
rows=[]
for label,assets in panels.items():
    sub = d[d.asset.isin(assets)]
    for row in s.itertuples():
        j = row.fold-1
        h = days[0 if row.strategy=="expanding" else j:10+j]
        v = days[10+j:12+j]
        assert (row.history_start,row.history_end,row.validation_start,row.validation_end,row.test_start,row.test_end)==(h[0],h[-1],v[0],v[-1],test[j],test[j])
        def avg(idx):
            return sub[sub.day.isin(idx)].groupby(["setting","asset"]).quality.mean().groupby("setting").mean()
        scores = pd.DataFrame({"hist":avg(h),"val":avg(v)})
        scores["mixed"] = sub[sub.day.isin(h.union(v))].groupby("setting").mixed.max()
        scores["score"] = (scores["hist"]+scores.val)/2
        eligible = scores.query("mixed == 0 and hist > 0 and val > 0").sort_values(
            ["score","val","setting"],ascending=[False,False,True])
        if label=="Available":
            assert eligible.index[0]==row.setting and np.isclose(eligible.score.iloc[0],row.selection_score)
        rows.append([label,row.strategy,row.fold,row.test_start,eligible.index[0],100*(eligible.score.iloc[0]-eligible.score.iloc[1])])
checks=pd.DataFrame(rows,columns=["sample","strategy","fold","date","winner","margin_pp"])
checks.to_csv(out/"selection_audit.csv",index=False)
print(checks.groupby(["sample","winner"]).margin_pp.agg(["size","min","max"]))

x = d[d.day.isin(test)]
q = x.pivot(index=["day","asset"],columns="setting",values="quality")
z = x[x.setting==winner].set_index(["day","asset"]).reindex(q.index)
comp = q[[winner,"legacy"]].copy()
comp["levels"] = z.level_elc
comp["vs_legacy"] = comp[winner]-comp.legacy
comp["vs_levels"] = comp[winner]-comp.levels
daily = comp.groupby("day").mean()*100
daily["assets"] = comp.groupby("day").size()
daily["minutes"] = z.groupby("day").minutes.sum()
save(daily,"paired_dates")
byasset = comp.groupby("asset").mean()*100
byasset["dates"] = comp.groupby("asset").size()
save(byasset.join(ric),"paired_assets")
print(byasset[["vs_legacy","vs_levels"]].gt(0).sum())
print(byasset.join(ric).sort_values("vs_legacy").iloc[[0,-1]])
print(daily[["vs_legacy","vs_levels"]].agg(["mean","std","min","max"]))
for k in ["vs_legacy","vs_levels"]:
    diff = daily[k]
    print(k,"leave-one-out", (diff.sum()-diff).agg(["min","max"])/9)
stats=[]
for label, assets in panels.items():
    block = comp[comp.index.get_level_values("asset").isin(assets)]
    stats.append(dict(panel=label,assets=block.index.get_level_values("asset").nunique(),
                      asset_days=len(block),**(100*block.groupby("day").mean().mean()).to_dict()))
coverage = pd.DataFrame(stats).set_index("panel")
save(coverage,"panel_checks")
print(coverage.to_string())
ranks = q.groupby("day").mean().mean().sort_values(ascending=False)
assert np.allclose(ranks,f.set_index("setting").loc[ranks.index,"quality"])
table = pd.DataFrame({"test_elc_pp":100*ranks,"full_sample_pp":100*g.set_index("setting").quality}).reindex(ranks.index)
table["family"]=table.index.str.split("_").str[0]
save(table,"ranking")
print(table.drop_duplicates("family"))
print(p[p.comparison!="setting"].pivot(index="method",columns="penalty",values="score").to_string())
assert np.allclose(matched.loc[["expanding","legacy"],"quality"],daily[[winner,"legacy"]].mean()/100)
print("skips",audit.skipped.sum()/412698,"test",audit.test_minutes.sum(),audit.test_days.sum())

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False,"pdf.fonttype":42,
                     "axes.titleweight":"bold","text.color":"#193249","axes.labelcolor":"#193249"})
colors=["#006f72","#a04a20","#374995"]
def export(fig,name):
    for ext in ["pdf","png"]:
        fig.savefig(out/(name+"."+ext),dpi=230,bbox_inches="tight",facecolor="white")
    plt.close(fig)

fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
for i,(col,label,key) in enumerate([(winner,"Selected GMM","expanding"),("legacy","Historical HDBSCAN","legacy"),("levels","Individual levels",None)]):
    ax[0].plot(range(10),daily[col],"o-",color=colors[i],ms=4,label=label)
    prefix="" if key else "level_"
    values=matched.loc[key or "expanding",[prefix+"future_elc"+u for u in ["_1m","","_15m"]]]
    ax[1].plot([0,1,5,15],[daily[col].mean(),*list(100*values)],"o-",color=colors[i],ms=4)
for axis in ax:
    axis.grid(axis="y",alpha=.25)
    axis.set_ylabel("Excess concentration (pp)")
ax[0].set_xticks(range(10),[str(int(k[-2:])) for k in test])
ax[0].set_xlabel("Trading date in October 2023")
ax[0].set_title("A   Held-out daily scores",loc="left")
ax[0].legend(frameon=False,loc="lower left",fontsize=9)
ax[0].set_ylim(13,33)
ax[1].set_xticks([0,1,5,15])
ax[1].set_xlabel("Minutes after detection")
ax[1].set_title("B   Depth inside the original intervals",loc="left")
export(fig,"performance")
fig,ax=plt.subplots(figsize=(8,8.8),layout="constrained")
order=table.index[::-1]
ax.barh(range(33),table.loc[order,"test_elc_pp"],color=[colors[0] if k==winner else colors[1] if k=="legacy" else "#87a6bb" for k in order])
ax.set_yticks(range(33),order,fontsize=8)
ax.set_xlabel("Mean test ELC (pp)")
ax.set_title("Fixed configurations on common test dates",loc="left")
ax.grid(axis="x",alpha=.2)
export(fig,"ranking")
fig,ax=plt.subplots(figsize=(9,9),layout="constrained")
grid=comp.vs_legacy.unstack("day").reindex(minutes.index)*100
grid=grid.loc[grid.mean(axis=1).sort_values(ascending=False).index]
cmap=plt.get_cmap("BrBG").copy()
cmap.set_bad("#d2d8e0")
lim=abs(grid).max().max()
im=ax.imshow(grid,cmap=cmap,vmin=-lim,vmax=lim,aspect="auto")
ax.set_xticks(range(10),[k[-2:] for k in test])
ax.set_yticks(range(39),ric.loc[grid.index],fontsize=8)
ax.set_title("Selected GMM minus historical HDBSCAN",loc="left")
ax.set_xlabel("October 2023 trading date    /    Grey indicates unavailable observations")
fig.colorbar(im,ax=ax,shrink=.65,label="Difference in ELC (pp)")
export(fig,"assets")


# Descriptive comparisons on the same ten dates. No ex post composite score.
metrics = f.set_index("setting").sort_index()
directions = {"quality":False, "top10_elc":False, "coverage":False, "both_sides":False,
              "future_elc_1m":False, "future_elc":False, "future_elc_15m":False,
              "future_volume_1m":False, "future_volume":False, "future_volume_15m":False,
              "raw_overlap":True, "overlap_pairs":True, "silhouette":False, "statistical":False}
r = pd.DataFrame({k:metrics[k].round(10).rank(ascending=asc,method="min")
                  for k,asc in directions.items()})
metrics["silhouette_asset_days"] = x.groupby("setting").silhouette.count()
metrics["overlap_asset_days"] = x.groupby("setting").raw_overlap.count()
save(metrics.join(r.add_prefix("rank_")), "all_metrics")
keys = ["quality","coverage","both_sides","future_elc_1m","future_elc","future_elc_15m",
        "future_volume","raw_overlap","overlap_pairs","silhouette","top10_elc"]
labels = ["ELC","Volume","Both sides","ELC +1","ELC +5","ELC +15","Volume +5",
          "Overlap","Pairs","Silhouette","Top-10 ELC"]
fig,ax = plt.subplots(figsize=(10,11),layout="constrained")
arr=r[keys].to_numpy()
ax.imshow(arr,cmap="Blues_r",aspect="auto",vmin=1,vmax=33)
for i,j in np.ndindex(arr.shape):
    ax.text(j,i,str(int(arr[i,j])) if np.isfinite(arr[i,j]) else "-",
            ha="center",va="center",color="white" if arr[i,j]<15 else "#122843",fontsize=9)
ax.set_yticks(range(len(r)),r.index,fontsize=9)
ax.set_xticks(range(len(keys)),labels,rotation=35,ha="left",fontsize=9)
ax.xaxis.tick_top()
ax.set_title("Ranks by metric on the ten test dates",loc="left",pad=16)
ax.set_xlabel("1 = highest value, except raw overlap rate and pair count where 1 = lowest. Ties share rank.\n"
              "Volume and ELC use retained intervals. Silhouette and overlap use raw assignments.",labelpad=14)
export(fig,"metric_ranks")
# Cross-check prices against metadata. Trades alone cannot verify resting order increments.
trade=[]
for asset in ["FR0010220475","FR0014000MR3"]:
    name=ric[asset]
    tick=pd.read_csv(root/"data/assets.csv").set_index("ISIN").at[asset,"Tick_step"]
    prices=root/"data/raw/OHLCV"/(name+"_OHLCV.csv")
    if not prices.exists():
        continue
    bars=pd.read_csv(prices)
    for day,block in bars.groupby(bars["Local Time"].str[:10]):
        if day not in days:
            continue
        close=block.Close.dropna()/tick
        trade.append(dict(asset=asset,RIC=name,date=day,tick=tick,valid_book_minutes=minutes.at[asset,day],
                          close_count=len(close),off_tick=(abs(close-close.round())>1e-5).sum(),
                          off_half_tick=(abs(2*close-(2*close).round())>1e-5).sum()))
if trade:
    pd.DataFrame(trade).to_csv(out/"price_grid_check.csv",index=False)
