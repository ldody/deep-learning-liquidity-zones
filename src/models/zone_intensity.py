"""Exploratory H2 test. All origin features are observable by minute t."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from reach_hazard import visible
from structure_report import sign_p, adjust
from zone_attraction import midpoint

BASE = ['imbalance', 'spread', 'prior']
FULL = BASE + ['lzi', 'persistent']


def signals(m, z):
    side = z.side.to_numpy()
    alive = np.ones(len(z), dtype=bool)
    for lag in (1, 2):
        t = pd.DatetimeIndex(z.minute) - pd.Timedelta(minutes=lag)
        alive &= visible(z, t, side, z.lower.to_numpy(), z.upper.to_numpy())
    weights = z.mass / (1 + z.distance_ticks)
    total = weights.groupby([z.minute,z.side]).sum().unstack().reindex(m.index)
    durable = weights.where(alive, 0).groupby([z.minute,z.side]).sum().unstack().reindex(m.index)
    denom = total.sum(axis=1)
    out = m[['imbalance','spread']].copy()
    out['lzi'] = (total[-1]-total[1])/denom
    out['persistent'] = (durable[-1]-durable[1])/denom
    valid = m.valid & m.spread.gt(0)
    for lag in (1,2):
        valid &= m.valid.reindex(m.index-pd.Timedelta(minutes=lag),fill_value=False).to_numpy()
    return out[valid & total.gt(0).all(axis=1)]


def build(m,z,asset):
    mid = midpoint(m,z,asset)
    x = signals(m.set_index('minute'),z)
    clock = x.index.hour*60+x.index.minute
    x = x.loc[(clock>=545)&(clock+15<1020)].copy()
    def ret(h):
        return 1e4*np.log(mid.reindex(x.index+pd.Timedelta(minutes=h)).to_numpy()
                          /mid.reindex(x.index).to_numpy())
    x['prior'] = -ret(-5)
    for h in [1,5,15]:
        x[str(h)] = ret(h)
    return x.assign(day=x.index.normalize(),asset=asset.ISIN).dropna()


def fit(x,cols,h):
    # Within-security slopes and historical security-specific intercepts.
    means = x.groupby('asset')[cols+[h]].mean()
    dm = x[cols+[h]] - means.loc[x.asset].to_numpy()
    beta,_,rank,_ = np.linalg.lstsq(dm[cols],dm[h],rcond=None)
    assert rank==len(cols)
    return beta,means[h]-means[cols]@beta


def run(root):
    frames=[]
    for asset in pd.read_csv('data/assets.csv').itertuples():
        folder=root/asset.ISIN
        frames.append(build(pd.read_parquet(folder/'minutes.parquet'),
                            pd.read_parquet(folder/'zones.parquet'),asset))
    x=pd.concat(frames,ignore_index=True)
    days=sorted(x.day.unique())
    assert len(days)==22 and x.asset.nunique()==39
    rows=[]
    bins=[]
    for day in days[12:]:
        train=x[x.day<day]
        test=x[x.day==day].copy()
        edges=train.lzi.abs().quantile(np.arange(1,10)/10)
        test['decile']=1+np.searchsorted(edges,test.lzi.abs())
        for h in ['1','5','15']:
            b,_=fit(test,FULL,h)
            errors=[]
            for cols in [BASE,FULL]:
                beta,intercept=fit(train,cols,h)
                pred=test[cols]@beta+test.asset.map(intercept)
                errors.append(((pred-test[h])**2).mean())
            rows.append(dict(day=day,h=int(h),n=len(test),lzi=b[-2],increment=b[-1],
                             persistent=b[-2]+b[-1],base_mse=errors[0],full_mse=errors[1],
                             skill=100*(1-errors[1]/errors[0])))
            signed=np.sign(test.lzi)*test[h]
            for k,g in signed.groupby(test.decile):
                bins.append(dict(day=day,h=int(h),decile=k,n=len(g),signed_bp=g.mean()))
    out=root/'reach'
    out.mkdir(exist_ok=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(out/'intensity_days.csv',index=False)
    pd.DataFrame(bins).to_csv(out/'intensity_deciles.csv',index=False)
    scores=[]
    for h,g in frame.groupby('h'):
        for term in ['lzi','increment','persistent','skill']:
            v=g[term].to_numpy()
            scores.append(dict(h=h,term=term,n=g.n.sum(),mean=v.mean(),positive_days=(v>0).sum(),
                               p=sign_p(v),block_p=sign_p(v.reshape(5,2).mean(1))))
    adjust(scores).to_csv(out/'intensity.csv',index=False)


if __name__=='__main__':
    run(Path(sys.argv[1]))

