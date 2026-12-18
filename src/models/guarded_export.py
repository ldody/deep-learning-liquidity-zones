"""Export guarded GMM zones and matched persistence from existing memberships only."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from cluster_comparison import ROOT, load_book
from zone_structure import Zone, guarded, select, overlap_share, measure
from liquidity import Liquidity
from tick_recovery import transform, version

SETTING = "gmm_k10_diag"


def export(folder, out, reference=None):
    cfg=json.loads((folder/"config.json").read_text())
    done=json.loads((folder/"complete.json").read_text())
    isin=cfg["source"].split("_")[0]
    path=ROOT/"data/processed/FOB/LOB"/cfg["source"]
    if (path.stat().st_size,path.stat().st_mtime_ns)!=(cfg["size"],cfg["mtime"]):
        raise ValueError("Book changed since fitting")
    rules=cfg["protocol"]
    horizons=rules["horizons"]
    asset,keys,latest,groups=load_book(path,cfg["start"],cfg["end"],cfg["limit"],cfg["per_day"],horizons,cfg["stride"])
    band="grid_version" in rules
    if band and rules["grid_version"]!=version(isin):
        raise ValueError("Grid mismatch")
    tick=1. if band else asset.Tick_step
    minutes,zones=[],[]
    for first in range(0,len(keys),100):
        src=folder/"chunks"/f"{first:06d}.parquet"
        frame=pd.read_parquet(src)
        if frame.empty:
            continue
        old=pd.read_csv(src.with_suffix(".csv"),usecols=["minute","setting","fit_status","mixed_side_zones"],parse_dates=["minute"])
        old=old[old.setting==SETTING].set_index("minute")
        for minute,g in frame.groupby("minute"):
            ref=old.loc[minute]
            valid=ref.fit_status=="ok" and ref.mixed_side_zones==0
            later={}
            for h in horizons:
                t=minute+pd.Timedelta(minutes=h)
                if t in latest.index:
                    later[h]=groups.get_group(latest.loc[t])
            if band:
                _,later,_=transform(groups.get_group(latest.loc[minute]),later,asset)
                g=g.assign(price=g.tick_index)
            book=Liquidity(g,tick,later,rules)
            book.tick=tick
            eligible,chosen=[],[]
            bid=g.loc[g.side==1,"price"].max()
            ask=g.loc[g.side==-1,"price"].min()
            amounts=[b[4].sum() for b in book.books]
            for sign,mask,prices,x,vol,current,_ in book.books:
                part=g[SETTING].to_numpy()[mask]
                raw=[]
                if valid:
                    for lab in np.unique(part[part>=0]):
                        keep=part==lab
                        raw.append(Zone(int(x[keep].min()),int(x[keep].max()),float(vol[keep].sum()),int(keep.sum()),lab))
                args=(vol.sum(),len(current),rules)
                candidates,retained=select(guarded(raw,*args),*args)
                eligible.append(candidates)
                chosen.append(retained)
                for z in retained:
                    lo,hi=prices.min()+np.array([z.lo,z.hi])*tick
                    dist=((bid+ask)/2-hi if sign==1 else lo-(bid+ask)/2)/tick
                    euros=g.loc[mask,"price" if not band else "tick_index"].to_numpy()
                    bounds=[euros[x==i][0] for i in (z.lo,z.hi)]
                    if band:
                        from tick_recovery import euros as convert
                        bounds=convert(bounds,isin)
                    zones.append(dict(minute=minute,side=sign,lower=bounds[0],upper=bounds[1],
                        distance_ticks=round(dist,6),width=z.width,mass=z.mass,share=z.mass/vol.sum(),
                        density=z.mass/z.width*len(current)/vol.sum(),coverage=current[z.lo:z.hi+1].sum()))
            metrics=measure(book,chosen)
            weight=1-overlap_share(eligible)
            minutes.append(dict(minute=minute,observed=latest.loc[minute],valid=valid,zones=metrics["zones"],
                spread=round((ask-bid)/tick,6),imbalance=(amounts[0]-amounts[1])/sum(amounts),
                quality=metrics["quality"],eval_cluster=metrics["quality"]*weight,
                **{f"eval_{h}m":metrics[f"elc_{h}m"]*weight for h in horizons}))
        print(isin,min(first+100,len(keys)),len(keys),flush=True)
    m=pd.DataFrame(minutes)
    if len(m)!=done["minutes"] or m.minute.duplicated().any():
        raise ValueError("Incomplete export")
    if reference:
        r=pd.read_csv(reference,parse_dates=["day"])
        r=r[(r.setting==SETTING)&(r["mode"]=="guarded")].set_index("day").sort_index()
        cols=["zones","quality","eval_cluster"]
        check=m.groupby(m.minute.dt.normalize())[cols].mean()
        pd.testing.assert_frame_equal(check,r[cols],check_names=False,check_dtype=False,atol=1e-8,rtol=0)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(zones).to_parquet(out/"zones.parquet",index=False)
    m.to_parquet(out/"minutes.parquet",index=False)


if __name__=="__main__":
    export(*map(Path,sys.argv[1:]))
