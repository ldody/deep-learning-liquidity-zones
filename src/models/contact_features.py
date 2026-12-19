"""Origin-only features for conditional contact with matched controls."""
import numpy as np
import pandas as pd
from contact_neighbors import neighbors


def history(z, valid):
    # One search table per asset. Intervals are disjoint within minute and side.
    t = pd.DatetimeIndex(z.minute)
    side = z.side.to_numpy()
    lo,hi = z.lower.to_numpy(),z.upper.to_numpy()
    def keys(times,prices):
        return np.rec.fromarrays([times.asi8,side,np.round(prices,6)],names='time,side,price')
    edges = keys(t,lo)
    order = edges.argsort()
    sorted_edges = edges[order]
    alive = np.ones(len(z),bool)
    observed = alive.copy()
    features = {}
    for k in range(1,11):
        prev = t-pd.Timedelta(minutes=k)
        observed &= valid.reindex(prev,fill_value=False).to_numpy()
        idx = np.searchsorted(sorted_edges,keys(prev,hi),side='right')-1
        j = order[idx]
        alive &= (idx>=0)&(edges.time[j]==prev.asi8)&(side[j]==side)&(hi[j]>=lo-1e-8)
        if k in (1,3,5,10):
            features[f'persist{k}'] = np.where(observed,alive.astype(float),np.nan)
    return features


def features(m,z,b,start):
    old = z.minute < start
    use = z.loc[~old]
    past = z.loc[old]
    assert past.minute.dt.normalize().nunique()==12
    def quartile(key):
        q = past[key].quantile([.25,.5,.75]).to_numpy()
        return np.searchsorted(q,use[key],side='left')+1
    first = m.index < start
    stamp = m.index+pd.Timedelta(minutes=1)
    ret = np.log(b.Close).diff()
    vol = ret.rolling(15).std().reindex(stamp).to_numpy()
    turnover = b.Volume.reindex(stamp).to_numpy()
    flow = use.groupby(['minute','side']).mass.transform('sum')
    all_mass = use.groupby('minute').mass.transform('sum')
    other = all_mass-flow
    comp = use.groupby(['minute','side']).mass.transform('size')-1
    def by_minute(values):
        return pd.Series(np.asarray(values),index=m.index).reindex(use.minute).to_numpy()
    def high(values):
        x=by_minute(values)
        return np.where(np.isfinite(x),x>np.nanmedian(np.asarray(values)[first]),np.nan)
    return dict(q_distance=quartile('distance_ticks'),q_size=quartile('share'),
                q_density=quartile('density'),zone_net=(flow-other).to_numpy()/all_mass.to_numpy(),
                other_net=(flow-use.mass-other).to_numpy()/all_mass.to_numpy(),
                competitors=comp.to_numpy(),crowded=(comp>=(past.groupby(['minute','side']).mass.transform('size').median())).to_numpy(),
                high_vol=high(vol),high_turnover=high(turnover),wide=high(m.spread),
                high_elc=high(m.quality),elc=by_minute(m.quality),
                spread_ticks=by_minute(m.spread),volatility=by_minute(vol),
                **history(use,m.valid),**neighbors(use,past.distance_ticks.median()))
