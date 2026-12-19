"""First passage from the last observed close, with the terminal step capped."""
import numpy as np
import pandas as pd

H=(1,5,15,30,60)


def trace(bars,stamp,idx,side,lo,hi,label,isin,tick):
    origin=bars.Close.reindex(stamp).to_numpy()[idx]
    edge=np.where(side==1,hi,lo)
    d=side*(origin-edge)
    assert (d>0).all()
    prev=origin.copy()
    best,total,squares=np.zeros((3,len(d)))
    hit=np.zeros(len(d),int)
    out={}
    for k in range(1,61):
        bar=bars.reindex(stamp+pd.Timedelta(minutes=k))
        extreme=np.where(side==1,bar.Low.to_numpy()[idx],bar.High.to_numpy()[idx])
        remaining=side*(extreme-edge)
        active=hit==0
        first=active & (remaining<=0)
        best=np.where(active,np.maximum(best,1-np.maximum(remaining,0)/d),best)
        hit[first]=k
        stop=np.where(first,edge,bar.Close.to_numpy()[idx])
        change=np.where(active,stop-prev,0.)
        total+=abs(change)
        squares+=change**2
        prev=stop
        if k in H:
            out[f'{label}_best{k}']=100*best
    elapsed=np.where(hit>0,hit,np.nan)
    speed=d/elapsed
    out[label+'_time']=hit
    out[label+'_points']=speed
    out[label+'_bps']=10000*speed/origin
    out[label+'_eff']=100*d/np.where(hit>0,total,np.nan)
    out[label+'_sd']=10000*np.sqrt(np.maximum(0,squares/elapsed-speed**2))/origin
    from tick_recovery import GRIDS
    def coords(price):
        if isin not in GRIDS:
            return price/tick
        bounds,steps,origins=GRIDS[isin]
        j=np.searchsorted(bounds,price,side='right')-1
        return origins[j]+(price-bounds[j])/steps[j]
    out[label+'_ticks']=abs(coords(origin)-coords(edge))/elapsed
    # Three complete close returns on either side, omitting the contact bar.
    t=stamp[idx]+pd.to_timedelta(hit,unit='min')
    for name,offset in [('pre',-4),('post',0)]:
        prices=np.column_stack([bars.Close.reindex(t+pd.Timedelta(minutes=offset+k)).to_numpy()
                                for k in range(4)])
        out[label+'_'+name]=np.std(np.diff(np.log(prices),axis=1),axis=1)*10000
    return out


def analyze(p,out):
    from combinations import CORE,features
    from conditional_contact import test,adjust
    f=features(p)
    ranks=pd.read_csv(out/'probability_rankings.csv',low_memory=False)
    rows,tests=[],[]
    for h in H:
        valid=p.follow.ge(h).to_numpy()
        hits=[]
        data={}
        for label,old in [('zone','real'),('ref','ctrl')]:
            t=p[label+'_time'].to_numpy()
            ok=(t>0)&(t<=h)
            hits.append(ok)
            best=p[f'{label}_best{h}'].to_numpy()
            assert np.isfinite(best[valid]).all()
            assert np.array_equal(best[valid]==100,ok[valid])
            direct=p[old].between(1,h).to_numpy()
            assert not (valid&direct&~ok).any()
            data[label+'_best']=best
            data[label+'_pass']=100.*ok
            data[label+'_cross_only']=100.*(ok&~direct)
            for level in (25,50,75):
                data[label+'_at'+str(level)]=100.*(best>=level)
            for key in ['time','points','bps','eff','sd']:
                v=p[label+'_'+key].to_numpy()
                assert np.isfinite(v[valid&ok]).all()
                data[label+'_reached_'+key]=np.where(ok,v,np.nan)
        both=hits[0]&hits[1]
        multi=both&(p.zone_time.to_numpy()>1)&(p.ref_time.to_numpy()>1)
        for label in ['zone','ref']:
            for key in ['time','points','bps','eff','sd']:
                v=p[label+'_'+key].to_numpy()
                data[label+'_paired_'+key]=np.where(both,v,np.nan)
                data[label+'_multi_'+key]=np.where(multi,v,np.nan)
        a=pd.DataFrame(data)
        for k in ['best','pass','paired_time','paired_bps','paired_eff','paired_sd']:
            d=(a['zone_'+k]-a['ref_'+k]).where(valid).dropna()
            perday=d.groupby(p.day).sum()*10/len(d)
            tests.append(test(perday,h=h,metric=k))
        cfg=ranks[ranks.h==h]
        for name,codes in [('All',[]),*zip(cfg.conditions,cfg[CORE].values)]:
            mask=valid.copy()
            for key,value in zip(CORE,codes):
                if value!='*':
                    mask &= f[key].to_numpy()==int(value)
            r=dict(h=h,conditions=name,pairs=mask.sum(),assets=p.asset[mask].nunique(),
                   zone_hits=(mask&hits[0]).sum(),control_hits=(mask&hits[1]).sum(),
                   paired=(mask&both).sum(),multi=(mask&multi).sum())
            r.update(a.loc[mask].mean().to_dict())
            rows.append(r)
    pd.DataFrame(rows).to_csv(out/'first_passage.csv',index=False)
    adjust(tests).rename(columns={'delta_pp':'gap'}).to_csv(out/'first_passage_tests.csv',index=False)


if __name__=='__main__':
    from conditional_contact import prepare
    from pathlib import Path
    import sys
    out=Path(sys.argv[1])
    analyze(prepare(pd.read_parquet(out/'pairs.parquet')),out)
