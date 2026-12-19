"""Pair-by-elapsed-minute conditional logistic models for first contact."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from structure_report import sign_p, adjust


def visible(z, times, side, lo, hi):
    """Intersect fixed targets with the last available completed minute's zones."""
    # Each minute/side has disjoint intervals. Find the last lower edge <= hi.
    def keys(t, s, price):
        return np.rec.fromarrays([t.asi8, s.astype(int), np.round(price, 6)],
                                 names='time,side,price')
    edges = keys(pd.DatetimeIndex(z.minute), z.side.to_numpy(), z.lower.to_numpy())
    order = edges.argsort()
    idx = np.searchsorted(edges[order], keys(times, side, hi), side='right') - 1
    j = order[idx]
    return ((idx >= 0) & (edges.time[j] == times.asi8) & (edges.side[j] == side)
            & (z.upper.to_numpy()[j] >= lo - 1e-8))


def event_rows(m, z, bars, ii, jj, bounds, hits, follow, side):
    # Conditioning on one event per stratum cancels minutes with zero or two hits.
    # Stop BOTH risk sets at the first contact, common censoring or minute 15.
    a, b = [np.where(t > 0, t, 61) for t in hits]
    h = np.minimum(a, b)
    limit = np.minimum(15, follow)
    keep = (a != b) & (h <= limit)
    origin = m.index[ii[keep]]
    rows = pd.DataFrame(dict(day=origin.normalize(), minute=origin.minute,
                             elapsed=h[keep], y=(a < b)[keep].astype(float)))
    rows['asset'] = m.asset.iloc[0]
    rolling = np.log(bars.Close).diff().rolling(15).std()
    delta = pd.to_timedelta(h[keep]-1, unit='min')
    for prefix, index, (lo,hi) in zip(('z','c'),(ii,jj),bounds):
        lo, hi = lo[keep], hi[keep]
        for stage, times in [('initial',m.index[index[keep]]),
                             ('updated',m.index[index[keep]]+delta)]:
            stamp = times + pd.Timedelta(minutes=1)
            close = bars.Close.reindex(stamp).to_numpy()
            gap = 10000*np.maximum.reduce([lo-close,close-hi,np.zeros(len(lo))])/close
            book = m.reindex(times)
            vol = rolling.reindex(stamp).to_numpy()
            valid = book.valid.eq(True).to_numpy() & (vol > 0) & (book.spread.to_numpy()>0)
            key = stage+'_'+prefix+'_'
            rows[key+'gap'] = np.log1p(gap)
            rows[key+'curve'] = np.log1p(gap)**2
            rows[key+'vol'] = np.log(np.where(valid,vol,np.nan))
            rows[key+'imb'] = side[keep]*book.imbalance.to_numpy()
            rows[key+'spread'] = book.spread.to_numpy()
            if stage=='updated':
                rows[prefix+'_visible'] = visible(z,times,side[keep],lo,hi).astype(int)
    rows['visibility'] = rows.z_visible - rows.c_visible
    assert rows.loc[rows.elapsed==1,'visibility'].eq(1).all()
    counts = dict(pairs=int((limit>0).sum()), risk_minutes=int(np.minimum(h,limit).sum()),
                  ties=int(((a==b)&(h<=limit)).sum()), discordant=len(rows))
    return rows, counts


def fit(g, stage, current):
    cols = ['gap','curve','vol','imb']
    if stage=='updated':
        cols.append('spread')
    X = np.column_stack([np.ones(len(g))]+[
        g[stage+'_z_'+k]-g[stage+'_c_'+k] for k in cols])
    if current:
        X = np.column_stack([X,g.visibility])
    y=g.y.to_numpy()
    def objective(beta):
        logits = X@beta
        return np.mean(np.logaddexp(0,logits)-y*logits), X.T@(expit(logits)-y)/len(y)
    result=minimize(objective,np.zeros(X.shape[1]),jac=True,method='BFGS',tol=1e-8)
    if np.max(np.abs(result.jac))>1e-6 or not np.isfinite(result.x).all():
        raise ValueError(result.message)
    return result.x[-1 if current else 0]


def report(frames, counts, out):
    events=pd.concat(frames,ignore_index=True)
    pd.DataFrame(counts).to_csv(out/'hazard_audit.csv',index=False)
    daily=[]
    for name, stage, current, spaced in [('initial','initial',False,False),
            ('updated_gap','updated',False,False),('visible','updated',True,False),
            ('visible_5min','updated',True,True)]:
        x=events.dropna(subset=[k for k in events if k.startswith(stage+'_')])
        if spaced:
            x=x[x.minute%5==0]
        for day,g in x.groupby('day'):
            daily.append(dict(model=name,day=day,n=len(g),zone_first=int(g.y.sum()),
                              beta=fit(g,stage,current)))
    daily=pd.DataFrame(daily)
    daily.to_csv(out/'hazard_days.csv',index=False)
    results=[]
    for name,g in daily.groupby('model',sort=False):
        assert len(g)==10
        b=g.beta.to_numpy()
        results.append(dict(model=name,n=g.n.sum(),odds_ratio=np.exp(b.mean()),
                            positive_days=(b>0).sum(),p=sign_p(b),
                            block_p=sign_p(b.reshape(5,2).mean(axis=1))))
    adjust(results).to_csv(out/'hazard.csv',index=False)
