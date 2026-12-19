"""Matched 15-minute price paths. All times refer to subsequent complete candles."""
import numpy as np
import pandas as pd
from structure_report import paired, adjust


def paths(bars, stamps, ix, ii, jj, bounds, hits, follow, lag, asset):
    keep = follow >= 15
    day = ix[ii[keep]].normalize()
    data = []
    for index, (lo, hi), hit in zip((ii, jj), bounds, hits):
        t = stamps[index[keep]]
        lo, hi, hit = lo[keep], hi[keep], hit[keep]
        closes = np.column_stack([bars.Close.reindex(t + pd.Timedelta(minutes=k)).to_numpy()
                                  for k in range(16)])
        distance = np.maximum(np.maximum(lo[:, None]-closes, closes-hi[:, None]), 0)
        assert (distance[:, 0] > 0).all()
        convergence = 100*(1-distance[:, -1]/distance[:, 0])
        capped = np.where((hit > 0) & (hit <= 15), hit, 15)
        reached = np.where((hit > 0) & (hit <= 15), hit, np.nan)
        # Use three complete returns on either side. Exclude the contact candle.
        changes = 10000*np.abs(np.diff(np.log(closes), axis=1))
        rows = np.flatnonzero((hit >= 4) & (hit <= 12))
        before, after = np.full((2, len(hit)), np.nan)
        for target, offset in [(before, -4), (after, 0)]:
            idx = hit[rows, None] + offset + np.arange(3)
            target[rows] = changes[rows[:, None], idx].mean(axis=1)
        data.append(dict(convergence_pct=convergence, capped_minutes=capped, hit_minutes=reached,
                         before_bp=before, after_bp=after, change_bp=after-before,
                         approach_bp=10000*(distance[:,0]-distance[:,-1])/closes[:,0]))
    results = []
    for metric in data[0]:
        a, b = [d[metric] for d in data]
        valid = np.isfinite(a+b)
        df = pd.DataFrame(dict(day=day[valid], zone=a[valid], control=b[valid]))
        result = df.groupby('day').agg(n=('zone','size'), zone=('zone','sum'), control=('control','sum'))
        results.append(result.reset_index().assign(asset=asset, metric=metric, clock='End' if lag else 'Start'))
    return pd.concat(results, ignore_index=True)


def summarize(frames, out):
    days = pd.concat(frames).groupby(['clock','metric','day'])[['zone','control','n']].sum().reset_index()
    for col in ['zone','control']:
        days[col] /= days.n
    days.to_csv(out/'path_days.csv',index=False)
    rows = []
    for (clock,metric),g in days.groupby(['clock','metric']):
        assert len(g)==10
        diff = (g.zone-g.control)
        stats = paired(diff/100)
        rows.append(dict(clock=clock,metric=metric,n=g.n.sum(),zone=g.zone.mean(),
                         control=g.control.mean(),difference=diff.mean(),p=stats['p'],block_p=stats['block_p']))
    adjust(rows).to_csv(out/'paths.csv',index=False)
