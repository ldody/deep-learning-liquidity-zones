"""Dynamic H2 pilot and full-panel workers. No clustering fits."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tick_recovery import GRIDS, indices
from reach_hazard import visible

MIN = pd.Timedelta(minutes=1)
BINS = ['<25%', '25-<50%', '50-<75%', '75-100%', '>100%']


def category(r):
    return np.select([r < .25, r < .50, r < .75, r <= 1], BINS[:4], default=BINS[4])


def worker(root, book, out):
    isin = book.name[:12]
    a = pd.read_csv('data/assets.csv').set_index('ISIN').loc[isin]
    m = pd.read_parquet(root/isin/'minutes.parquet').set_index('minute').sort_index().loc['2023-10-18':'2023-10-31']
    z = pd.read_parquet(root/isin/'zones.parquet')
    z = z[z.minute.isin(m.index)].copy()
    raw = pd.read_parquet(book)
    if 'index' in raw:
        raw = raw.set_index('index')
    d = raw.loc[raw.index.isin(m.observed)].reset_index().drop_duplicates()
    del raw
    d['minute'] = d['index'].dt.floor('min')
    buy = d.side.eq('Buy')
    bid = d[buy].groupby('minute').price.max().reindex(m.index)
    ask = d[~buy].groupby('minute').price.min().reindex(m.index)
    def tick(x):
        return indices(x,isin) if isin in GRIDS else np.rint(np.asarray(x)/a.Tick_step)
    bt, at = tick(bid), tick(ask)
    np.testing.assert_allclose(at-bt, m.spread, atol=1e-6)
    mid = (bt+at)/2
    # Sum original same-side depth inside fixed boundaries, including unassigned levels.
    radius = a['1min']
    band = d.price.between(d.minute.map(bid)-radius,d.minute.map(ask)+radius)
    d['sign'] = np.where(buy,1,-1)
    total = d[band].groupby(['minute','sign'])['size'].sum()
    depth = d.groupby(['minute','sign',d.price.round(6)])['size'].sum()
    del d
    def price(x):
        if isin in GRIDS:
            from tick_recovery import euros
            return euros(x,isin)
        return np.round(x*a.Tick_step,6)
    def volume(t,side,lo,width):
        value = np.zeros(len(t))
        for k in range(int(width.max())):
            use = k < width
            key = pd.MultiIndex.from_arrays([t[use],side[use],price(lo[use]+k)])
            value[use] += depth.reindex(key,fill_value=0).to_numpy()
        return value
    i = m.index.get_indexer(z.minute)
    lo,hi = tick(z.lower),tick(z.upper)
    side = z.side.to_numpy()
    width = hi-lo+1
    np.testing.assert_array_equal(width,z.width)
    initial = volume(m.index[i],side,lo,width)
    demand = total.reindex(pd.MultiIndex.from_arrays([z.minute,side])).to_numpy()
    np.testing.assert_allclose(initial/demand,z.coverage,atol=1e-7,rtol=0)
    np.testing.assert_allclose(side*(mid[i]-np.where(side==1,hi,lo)),z.distance_ticks,atol=1e-6)
    print(isin,'Verified',len(z),'intervals',flush=True)
    close = pd.read_csv('data/raw/OHLCV/'+a.RIC+'_OHLCV.csv',index_col=0,parse_dates=True).Close
    vol = np.log(close).diff().rolling(15).std().reindex(m.index+MIN).to_numpy()
    spread = at-bt
    ok = (spread>0)&np.isfinite(vol)&(vol>0)
    clock = (m.index.hour*60+m.index.minute).to_numpy()
    starts = (clock[i]>=555)&(clock[i]<=1004)&(clock[i]%5==0)&ok[i]
    # Track until first quote-midpoint contact, loss of observation or minute 15.
    active = np.flatnonzero(starts)
    frames=[]
    outcome = np.full(len(z),'censored',dtype=object)
    settled = np.zeros(len(z),bool)
    for age in range(16):
        t = m.index[i[active]]+age*MIN
        j = m.index.get_indexer(t)
        good = (j>=0)&(spread[j]>0)
        j, active = j[good],active[good]
        gap = side[active]*(mid[j]-np.where(side[active]==1,hi[active],lo[active]))
        if age:
            remaining = volume(m.index[j],side[active],lo[active],width[active])/initial[active]
            # Both outcomes are observed on the minute grid. Keep simultaneous events separate.
            hit, gone = gap<=0, remaining<.25
            first = ~settled[active] & (hit|gone)
            outcome[active[first]] = np.select([hit & gone,hit,gone],['same_minute','reached','depleted'],default='censored')[first]
            settled[active[first]] = True
            if age==15:
                outcome[active[~settled[active]]] = 'neither'
            frames.append(pd.DataFrame(dict(id=active,j=j,age=age,gap=gap,retention=remaining)))
        active = active[gap>0]
    f = pd.concat(frames,ignore_index=True)
    f['next_gap'] = f.groupby('id').gap.shift(-1)
    f = f[(f.gap>0)&f.next_gap.notna()].copy()
    f = f[ok[f.j.to_numpy()]].copy()
    j = f.j.to_numpy()
    ids = f.id.to_numpy()
    sign = side[ids]
    gap = f.gap.to_numpy()
    # Match each at-risk minute afresh using current information only.
    best = np.full(len(f),np.inf)
    match = np.full(len(f),-1)
    for shift in list(range(-29,-4))+list(range(5,30)):
        k = m.index.get_indexer(m.index[j]+shift*MIN)
        cost = np.abs(np.log(vol[k]/vol[j]))
        u = np.flatnonzero((k>=0)&ok[k]&(spread[k]==spread[j])&(clock[k]//30==clock[j]//30)
                           &(cost<=np.log(1.25))&(cost<best))
        if not len(u):
            continue
        near = mid[k[u]]-sign[u]*gap[u]
        far = near-sign[u]*(width[ids[u]]-1)
        conflict = visible(z,m.index[k[u]],sign[u],price(np.minimum(near,far)),price(np.maximum(near,far)))
        u = u[~conflict]
        match[u],best[u] = k[u],cost[u]
    k = match
    future = m.index.get_indexer(m.index[k]+MIN)
    good = (k>=0)&(future>=0)&(spread[future]>0)&(clock[k]<1019)
    f['zone'] = np.minimum(gap,gap-f.next_gap)
    f['control'] = np.minimum(gap,sign*(mid[k]-mid[future]))
    f['size'] = initial[ids]/demand[ids]
    f['imbalance'] = sign*(m.imbalance.to_numpy()[j]-m.imbalance.to_numpy()[k])
    f['day'] = m.index[j].normalize()
    f['side'] = sign
    f['width'] = width[ids]
    f['spread'] = spread[j]
    f['asset'] = isin
    f['matched'] = good
    f.loc[~good,'control'] = np.nan
    out.mkdir(parents=True,exist_ok=True)
    pd.Series(outcome[starts]).value_counts().rename_axis('outcome').to_csv(out/(isin+'.csv'),header=['n'])
    f.to_parquet(out/(isin+'.parquet'),index=False)
    print('Matched',good.sum(),'of',len(f),flush=True)


def report(root, pilot=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from structure_report import sign_p, adjust
    files = sorted((root/'books').glob('*.parquet'))
    expected = {'NL0000235190'} if pilot else set(pd.read_csv('data/assets.csv').ISIN)
    if {p.stem for p in files} != expected:
        raise ValueError('Missing or unexpected assets')
    out = root/'report'
    out.mkdir(exist_ok=True)
    events = pd.concat([pd.read_csv(p.with_suffix('.csv')) for p in files]).groupby('outcome').n.sum()
    events.to_csv(out/'outcomes.csv')
    data = pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)
    x = data[data.matched].copy()
    if set(x.asset)!=expected or x.day.nunique()!=10:
        raise ValueError('Incomplete matched panel')
    x['group'] = category(x.retention)
    x['difference'] = x.zone-x.control
    x['size10'] = x['size']*10-1
    x['retained'] = np.log2(1+x.retention)-1
    x['interaction'] = x.retained*x.size10
    x['distance'] = np.log1p(x.gap)
    means = x.groupby(['day','group'])[['zone','control','difference']].mean()
    means.to_csv(out/'days.csv')
    table = means.groupby('group').mean().reindex(BINS)
    table['n'] = x.groupby('group').size()
    table['days'] = means.groupby('group').size()
    table.to_csv(out/'retention.csv')
    terms=['retained','size10','interaction','age','distance','width','spread','side','imbalance']
    coef=[]
    for day,g in x.groupby('day'):
        cols=terms+['difference']
        dm=g[cols]-g.groupby('asset')[cols].transform('mean')
        beta,_,rank,_=np.linalg.lstsq(dm[terms],dm.difference,rcond=None)
        assert rank==len(terms)
        coef.append(dict(day=day,**dict(zip(terms,beta))))
    coef=pd.DataFrame(coef)
    coef.to_csv(out/'coefficients.csv',index=False)
    rows=[]
    for name in terms[:3]:
        v=coef[name].to_numpy()
        rows.append(dict(term=name,estimate=v.mean(),positive=int((v>0).sum()),
                         p=sign_p(v),block_p=sign_p(v.reshape(5,2).mean(1))))
    effects=adjust(rows)
    effects.to_csv(out/'effects.csv',index=False)
    title='Airbus pilot' if pilot else '39-security panel'
    fig,ax=plt.subplots(figsize=(7,3.6),layout='constrained')
    ax.axhline(0,color='#45505b',linewidth=.8)
    ax.bar(table.index,table.difference,color=np.where(table.difference>=0,'#087c74','#bc532e'),width=.65)
    ax.set(title=title+' | Next-minute approach relative to controls',
           xlabel='Displayed volume remaining in the original interval',
           ylabel='Difference in ticks')
    ax.spines[['top','right']].set_visible(False)
    for ext in ['png','pdf']:
        fig.savefig(out/('retention.'+ext),dpi=200)
    lines=['# '+title+' | Dynamic attraction','',
           f'{events.sum():,} detections and {len(x):,} matched observations out of {len(data):,} eligible follow-up observations. Repeated measurements are dependent.','',
           '| Retention | N | Dates | Zone ticks | Control ticks | Difference |','|---|---:|---:|---:|---:|---:|']
    for k,row in table.iterrows():
        lines.append(f'| {k} | {row.n:,.0f} | {row.days:.0f} | {row.zone:+.4f} | {row.control:+.4f} | {row.difference:+.4f} |')
    lines+=['','![Matched approach](retention.png)','','Positive differences indicate greater progress toward the original zone. Each date receives equal weight within a category.','','| First observed outcome | Detections | Share |','|---|---:|---:|']
    for k,n in events.items():
        lines.append(f'| {k} | {n:,} | {100*n/events.sum():.2f}% |')
    lines+=['','| Term | Estimate | Positive dates | Daily Holm p | Block Holm p |','|---|---:|---:|---:|---:|']
    for row in effects.itertuples():
        lines.append(f'| {row.term} | {row.estimate:+.5f} | {row.positive}/10 | {row.p_holm:.4f} | {row.block_p_holm:.4f} |')
    lines+=['','The retention coefficient compares full retention with zero at an initial volume share of 10%. Size is measured in ten percentage point increments at full retention. The interaction captures how the retention slope changes with size. The five two-session blocks provide coarse inference. This follow-up is exploratory.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--book',type=Path)
    parser.add_argument('--export',type=Path,default=Path('results/guarded_120875'))
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    if args.book:
        worker(args.export,args.book,args.output/'books')
    else:
        report(args.output,args.pilot)
