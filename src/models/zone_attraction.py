"""Directional price attraction toward proximity-weighted displayed volume."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from structure_report import adjust, sign_p


def midpoint(m, z, asset):
    from tick_recovery import GRIDS, indices, euros
    edge = np.where(z.side.eq(1),z.upper,z.lower)
    banded = asset.ISIN in GRIDS
    tick = indices(edge,asset.ISIN) if banded else np.rint(edge/asset.Tick_step)
    center = (tick + z.side*z.distance_ticks).groupby(z.minute)
    assert (center.max()-center.min()).abs().max()<1e-5
    book = m.set_index('minute')
    mid = center.first()
    half = book.spread.reindex(mid.index)/2
    def price(i):
        return euros(i.to_numpy(),asset.ISIN) if banded else i*asset.Tick_step
    return pd.Series((price(mid-half)+price(mid+half))/2,index=mid.index)


def measure(m, z, close, mid):
    m = m.set_index('minute').sort_index()
    stamp = m.index + pd.Timedelta(minutes=1)
    prices = pd.DataFrame({h: close.reindex(stamp + pd.Timedelta(minutes=h)).to_numpy()
                           for h in (0, 1, 5, 15)}, index=m.index)
    quotes = pd.DataFrame({h: mid.reindex(m.index + pd.Timedelta(minutes=h)).to_numpy()
                           for h in prices},index=m.index)
    current = z.minute.map(prices[0])
    eligible = ((z.side.eq(1) & z.upper.lt(current)) |
                (z.side.eq(-1) & z.lower.gt(current)))
    weights = z.mass / (1 + z.distance_ticks)
    sums = weights[eligible].groupby([z.minute, z.side]).sum().unstack().reindex(
        index=m.index, columns=[1, -1])
    direction = np.sign(sums[-1] - sums[1])
    keep = (m.valid & m.spread.gt(0) & sums.gt(0).all(axis=1) & direction.abs().eq(1)
            & (m.index.hour*60 + m.index.minute + 15 < 17*60)
            & prices.gt(0).all(axis=1) & np.isfinite(prices).all(axis=1))
    frames = []
    common = keep & quotes.gt(0).all(axis=1)
    all_sums = weights.groupby([z.minute,z.side]).sum().unstack().reindex(index=m.index,columns=[1,-1])
    all_dir = np.sign(all_sums[-1]-all_sums[1])
    full = (m.valid & m.spread.gt(0) & all_sums.gt(0).all(axis=1) & all_dir.abs().eq(1)
            & (m.index.hour*60 + m.index.minute + 15 < 17*60) & quotes.gt(0).all(axis=1))
    for series,levels,signal,mask in [('close',prices,direction,keep),
                                      ('mid_same_signal',quotes,direction,common),
                                      ('mid_all_zones',quotes,all_dir,full)]:
        for h in [1, 5, 15]:
            move = (signal * 10000 * np.log(levels[h]/levels[0]))[mask]
            frame = pd.DataFrame(dict(toward=100.*move.gt(0), away=100.*move.lt(0),
                                      flat=100.*move.eq(0), signed_bp=move))
            day = frame.groupby(frame.index.normalize())
            frames.append(day.mean().assign(n=day.size(), horizon=h,series=series).rename_axis('day').reset_index())
    return pd.concat(frames, ignore_index=True)


def run(root):
    out = root/'reach'
    out.mkdir(exist_ok=True)
    frames = []
    days = sorted(pd.read_csv(root/'report/daily.csv', usecols=['day']).day.unique())[12:]
    assert len(days)==10
    for a in pd.read_csv('data/assets.csv').itertuples():
        m = pd.read_parquet(root/a.ISIN/'minutes.parquet')
        z = pd.read_parquet(root/a.ISIN/'zones.parquet')
        close = pd.read_csv('data/raw/OHLCV/'+a.RIC+'_OHLCV.csv',index_col='Local Time',
                            parse_dates=True).Close
        m, z = m[m.minute>=days[0]],z[z.minute>=days[0]]
        frames.append(measure(m,z,close,midpoint(m,z,a)).assign(asset=a.ISIN))
    panel = pd.concat(frames, ignore_index=True)
    assert len(panel)==39*10*9 and panel.n.min()>0
    panel.to_csv(out/'attraction_asset_days.csv',index=False)
    rows=[]
    for (series,h),g in panel.groupby(['series','horizon']):
        daily=g.groupby('day')[['toward','away','flat','signed_bp']].mean()
        b=daily.signed_bp.to_numpy()
        rows.append(dict(series=series,horizon=h,n=g.n.sum(),**daily.mean().to_dict(),positive_days=(b>0).sum(),
                         p=sign_p(b),block_p=sign_p(b.reshape(5,2).mean(1))))
    adjust(rows).to_csv(out/'attraction.csv',index=False)


if __name__=='__main__':
    run(Path(sys.argv[1]))
