"""Reproduce the October guarded-panel audit and paired first-contact study."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from tick_recovery import GRIDS, indices, euros

root=Path(sys.argv[1])
out=root/'reach'
out.mkdir(exist_ok=True)
assets=pd.read_csv('data/assets.csv').set_index('ISIN')
d=pd.read_csv(root/'report/daily.csv')
d=d[(d.setting=='gmm_k10_diag')&(d['mode']=='guarded')]
assert len(d)==858 and set(d.asset)==set(assets.index)
days=sorted(d.day.unique())[12:]
from reach_paths import paths, summarize
import reach_hazard
from first_passage import trace
from contact_features import features
hazard_frames=[]
hazard_counts=[]
path_frames=[]
records=[]
panels=[]
sides=[]
for isin,a in assets.iterrows():
    m=pd.read_parquet(root/isin/'minutes.parquet').sort_values('minute').set_index('minute')
    z=pd.read_parquet(root/isin/'zones.parquet')
    assert m.index.is_unique and m.observed.dt.floor('min').eq(m.index).all()
    np.testing.assert_array_equal(m.zones,z.groupby('minute').size().reindex(m.index,fill_value=0))
    cols=['quality','eval_cluster','zones']
    chk=m.groupby(m.index.strftime('%Y-%m-%d'))[cols].mean()
    ref=d[d.asset==isin].set_index('day').sort_index()
    assert chk.index.equals(ref.index)
    np.testing.assert_allclose(chk,ref[cols],atol=1e-8,rtol=0)
    b=pd.read_csv('data/raw/OHLCV/'+a.RIC+'_OHLCV.csv',index_col='Local Time',parse_dates=True).sort_index()
    traits=features(m,z,b,days[0])
    m=m.loc[days[0]:].copy()
    thresholds=z.loc[z.minute<days[0],['distance_ticks','share']].median()
    z=z[z.minute>=days[0]].copy()
    m['day']=m.index.strftime('%Y-%m-%d')
    m['asset']=isin
    panels.append(m)
    for s,g in z.groupby('side'):
        sides.append(dict(asset=isin,side=s,n=len(g),minutes=len(m),**g[['width','distance_ticks','density','share','coverage']].sum()))
    ix=m.index
    i=ix.get_indexer(z.minute)
    side=z.side.to_numpy()
    w=z.width.to_numpy(int)
    dist=z.distance_ticks.to_numpy()
    spread=m.spread.to_numpy()
    near=np.where(side==1,z.upper,z.lower)
    ticks=indices(near,isin) if isin in GRIDS else np.rint(near/a.Tick_step)
    mid=ticks+side*dist
    base=pd.Series(mid,index=i).groupby(level=0)
    assert (base.max()-base.min()).abs().max()<1e-5
    center=base.first().reindex(range(len(m))).to_numpy()
    # Relative tick 0 denotes the best quote on either side.
    off=dist-spread[i]/2
    assert np.allclose(off,np.rint(off))
    off=off.astype(int)
    assert off.min()>=0
    occupied=np.zeros((len(m),2,int((off+w).max())+1),bool)
    for k in range(w.max()):
        sel=w>k
        occupied[i[sel],(side[sel]<0).astype(int),off[sel]+k]=True
    tm=ix.hour.to_numpy()*60+ix.minute.to_numpy()
    def price(t):
        return euros(t,isin) if isin in GRIDS else np.round(t*a.Tick_step,6)
    for lag in [1,0]:
        # lag one for end-labelled bars, lag zero for start-labelled bars
        stamp=ix+pd.Timedelta(minutes=lag)
        close=b.Close.reindex(stamp).to_numpy()
        vol=np.log(b.Close).diff().rolling(15).std().reindex(stamp).to_numpy()
        ok=(tm>=555)&m.valid.to_numpy()&(spread>0)&np.isfinite(center+vol+close)&(vol>0)
        # Work in 30-minute time bins; match by nearest log volatility.
        match=np.full(len(z),-1)
        best=np.full(len(z),np.inf)
        distance_close=side*(close[i]-near)
        for shift in list(range(-29,-4))+list(range(5,30)):
            j=(i+shift).clip(0,len(m)-1)
            q=ok[i]&ok[j]&(distance_close>0)&(tm[j]//30==tm[i]//30)&(ix.day.to_numpy()[i]==ix.day.to_numpy()[j])&(abs(tm[i]-tm[j])>=5)&(spread[i]==spread[j])
            with np.errstate(divide='ignore',invalid='ignore'):
                cost=np.abs(np.log(vol[j]/vol[i]))
            q &= (cost<=np.log(1.25))&(cost<best)
            l=np.flatnonzero(q)
            if not len(l): continue
            conflict=np.zeros(len(l),bool)
            for k in range(w[l].max()):
                conflict|=(k<w[l])&occupied[j[l],(side[l]<0).astype(int),np.minimum(off[l]+k,occupied.shape[2]-1)]
            l=l[~conflict]
            l=l[side[l]*(close[j[l]]-price(center[j[l]]-side[l]*dist[l]))>0]
            best[l]=cost[l]
            match[l]=j[l]
        l=np.flatnonzero(match>=0)
        ii,jj=i[l],match[l]
        cnear=center[jj]-side[l]*dist[l]
        cfar=cnear-side[l]*(w[l]-1)
        low=price(np.minimum(cnear,cfar))
        high=price(np.maximum(cnear,cfar))
        assert np.all((high>=low)&(low>0))
        def hit(p,lower,upper):
            time=np.zeros(len(l),int)
            alive=np.ones(len(l),bool)
            for h in range(1,61):
                bar=b.reindex(stamp+pd.Timedelta(minutes=h))
                lo,hi=bar.Low.to_numpy()[p],bar.High.to_numpy()[p]
                alive &= (tm[p]+h<1020)&np.isfinite(lo+hi)
                time[alive]=-h
                touch=alive&(lo<=upper)&(hi>=lower)
                time[touch]=h
                alive[touch]=False
            return time
        real=hit(ii,z.lower.to_numpy()[l],z.upper.to_numpy()[l])
        ctrl=hit(jj,low,high)
        # Common potential follow-up, irrespective of actual touches.
        follow=np.zeros(len(m),int)
        for h in range(1,61):
            bar=b.reindex(stamp+pd.Timedelta(minutes=h))
            follow+=((follow==h-1)&(tm+h<1020)&np.isfinite((bar.Low+bar.High).to_numpy()))
        endpoints={}
        if lag == 1:
            # Centers are recoverable only at minutes containing guarded zones.
            mid=(price(center-spread/2)+price(center+spread/2))/2
            quotes=pd.Series(mid,index=ix)
            for label,idx,lo,hi in [('zone',ii,z.lower.to_numpy()[l],z.upper.to_numpy()[l]),
                                    ('ref',jj,low,high)]:
                endpoints.update(trace(b,stamp,idx,side[l],lo,hi,label,isin,a.Tick_step))
                def distance_to(target):
                    return np.maximum(0,np.maximum(lo-target,target-hi))
                initial=distance_to(mid[idx])
                assert (initial>0).all()
                for h in (1,5,15,30,60):
                    delta=pd.Timedelta(minutes=h)
                    last=quotes.reindex(ix[idx]+delta).to_numpy()
                    endpoints[f'{label}_mid{h}']=100*(1-distance_to(last)/initial)
                    endpoints[f'{label}_bp{h}']=10000*(initial-distance_to(last))/mid[idx]
                    trade=b.Close.reindex(stamp[idx]+delta).to_numpy()
                    endpoints[f'{label}_close{h}']=100*(1-distance_to(trade)/distance_to(close[idx]))
            events, audit = reach_hazard.event_rows(m,z,b,ii,jj,
                [(z.lower.to_numpy()[l],z.upper.to_numpy()[l]),(low,high)],
                [real,ctrl],np.minimum(follow[ii],follow[jj]),side[l])
            hazard_frames.append(events)
            hazard_counts.append(dict(asset=isin,**audit))
        path_frames.append(paths(b,stamp,ix,ii,jj,
            [(z.lower.to_numpy()[l],z.upper.to_numpy()[l]),(low,high)],
            [real,ctrl],np.minimum(follow[ii],follow[jj]),lag,isin))
        records.append(pd.DataFrame(dict(**endpoints,**({k:v[l] for k,v in traits.items()} if lag==1 else {}),asset=isin,minute=ix[ii],control=ix[jj],lag=lag,
            side=side[l],distance=dist[l],width=w[l],density=z.density.to_numpy()[l],
            origin_imbalance=m.imbalance.to_numpy()[ii],control_imbalance=m.imbalance.to_numpy()[jj],
            share=z.share.to_numpy()[l],near=dist[l]<=thresholds.distance_ticks,
            large=z.share.to_numpy()[l]>thresholds.share,
            real=real,ctrl=ctrl,follow=np.minimum(follow[ii],follow[jj]),
            logvol=np.log(vol[ii]/vol[jj]),imbalance=side[l]*(m.imbalance.to_numpy()[ii]-m.imbalance.to_numpy()[jj]),
            close_gap=(distance_close[l]-side[l]*(close[jj]-price(cnear)))/np.maximum(price(cnear+1)-price(cnear),1e-6))))
    print(isin,len(l),flush=True)
pd.concat(records,ignore_index=True).to_parquet(out/'pairs.parquet',index=False)
pd.concat(panels).to_parquet(out/'minutes.parquet')
pd.DataFrame(sides).to_csv(out/'sides.csv',index=False)
summarize(path_frames,out)
reach_hazard.report(hazard_frames,hazard_counts,out)
