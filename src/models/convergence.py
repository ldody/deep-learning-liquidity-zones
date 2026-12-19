"""Pair-weighted contact and endpoint convergence on the same observations."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from conditional_contact import prepare, HORIZONS, test, adjust
from neighbor_report import panels


def summarize(x, title, code, names):
    metrics=['hit','closer','mid','bp','speed','close']
    cols=[prefix+k for prefix in ('zone_','ref_') for k in metrics]
    group=x.groupby(code,observed=True)
    r=group[cols].mean()
    for k in metrics:
        r[k+'_gap']=r['zone_'+k]-r['ref_'+k]
    r['pairs']=group.size()
    r['assets']=group.asset.nunique()
    r['days']=group.day.nunique()
    r['condition']=[names[int(i)] for i in r.index]
    return r.assign(panel=title)


def regression(x,h):
    # One row per matched pair. Absorb security x date x half-hour effects.
    x=x.dropna(subset=['persist3','volatility'])
    a=pd.DataFrame(dict(distance=np.log1p(x.distance),width=np.log(x.width),
        bid=x.bid.astype(float),spread=x.spread_ticks,volatility=np.log(x.volatility),
        close_gap=x.close_gap,logvol=x.logvol,imbalance=x.imbalance,
        size=np.log(x.share),book=x.side*x.origin_imbalance,other=x.other_net,
        competitors=np.log1p(x.competitors),persistence=x.persist3,
        larger_rival=(x.mass_rank>1).astype(float),same_nearest=(x.rival_nearest==1).astype(float)))
    a=(a-a.mean())/a.std()
    a['distance_size']=a.distance*a['size']
    a['size_persistence']=a['size']*a.persistence
    outcomes=['hit','closer','mid','bp']
    for k in outcomes:
        a[k]=x['zone_'+k]-x['ref_'+k]
    a-=a.groupby([x.asset,x.minute.dt.floor('30min')]).transform('mean')
    b,_,rank,_=np.linalg.lstsq(a.values[:,:-4],a.values[:,-4:],rcond=None)
    assert rank==len(b)
    return pd.DataFrame(b,columns=outcomes,index=a.columns[:-4]).rename_axis('variable').reset_index().assign(h=h,pairs=len(x))


def run(p,out):
    rows,models,tests=[],[],[]
    for h in HORIZONS:
        y=p[p.follow>=h]
        x=y.dropna(subset=[f'{k}_{v}{h}' for k in ('zone','ref') for v in ('mid','close')]).copy()
        for label,key in [('zone','real'),('ref','ctrl')]:
            x[label+'_hit']=100.*x[key].between(1,h)
            for v in ('mid','bp','close'):
                x[label+'_'+v]=x[f'{label}_{v}{h}']
            x[label+'_closer']=100.*(x[label+'_mid']>1e-8)
            x[label+'_speed']=x[label+'_bp']/h
        for k in ('hit','closer','mid','bp','close'):
            d=(x['zone_'+k]-x['ref_'+k]).groupby(x.day).sum()*10/len(x)
            tests.append(test(d,h=h,metric=k))
        models.append(regression(x,h))
        parts=[summarize(x,'Overall',x.near*0,['All'])]
        for title,mask,code,names in panels(x):
            parts.append(summarize(x.loc[mask],title,code[mask],names))
        for title,col in [('Distance',x.q_distance),('Size',x.q_size),('Density',x.q_density)]:
            parts.append(summarize(x,title,col-1,['Q1','Q2','Q3','Q4']))
        for title,col in [('Size',x.q_size),('Density',x.q_density)]:
            parts.append(summarize(x,'Distance by '+title,4*(x.q_distance-1)+col-1,
                [f'Q{i} / Q{j}' for i in range(1,5) for j in range(1,5)]))
        good=x.persist3.notna()
        parts.append(summarize(x[good],'Size by persistence',2*(x.q_size[good]-1)+x.persist3[good],
            [f'Q{i} / {j}' for i in range(1,5) for j in ('no','yes')]))
        rows.append(pd.concat(parts).assign(h=h,eligible_overall=len(y)))
    data=pd.concat(rows,ignore_index=True)
    data.to_csv(out/'convergence.csv',index=False)
    pd.concat(models).to_csv(out/'convergence_models.csv',index=False)
    adjust(tests).rename(columns={'delta_pp':'difference'}).to_csv(out/'convergence_tests.csv',index=False)


def render(out):
    data=pd.read_csv(out/'convergence.csv')
    tests=pd.read_csv(out/'convergence_tests.csv').set_index(['h','metric'])
    lines=["""# Contact and convergence on matched pairs

Each pair receives equal weight. This differs from the equal-date weighting in [the contact tables](CONTACT_TABLES.md). For each horizon we keep pairs with complete candle follow-up and both midpoint and closing-price endpoints. The quote midpoint can be recovered only in minutes with retained zones. At 15 minutes this restriction removes 63 of 288,446 pairs. There are ten evaluation dates throughout.

**Hit** means a candle range intersected the original interval at least once. **Closer** means the midpoint ended strictly nearer to that interval than it began. A price can approach without touching, or touch and then move away. Neither probability is conditional on the other event.

**Distance reduction** equals 100 times one minus final distance divided by initial distance. Distance is zero inside the original interval and otherwise measured to its closest edge. Moving from two ticks away to six gives -200%. Small initial distances can dominate this average. **Approach in basis points** scales the distance decrease by the initial midpoint instead. Speed is that decrease per elapsed minute, including reversals.

Each pair of rates below shows zone / control, followed by the zone minus control difference. Rates are percentages and rate differences are percentage points. The last two columns report differences in mean distance reduction and approach. Categories follow [the neighborhood definitions](CONTACT_TABLES.md#competing-zones). Only overall contrasts carry significance markers.

## All horizons"""]
    def table(g,overall=False):
        lines.extend(['','| Group | Pairs | Assets | Hit % | Hit gap | Closer % | Closer gap | Reduction gap (pp) | Approach gap (bp) |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for r in g.itertuples():
            def gap(name):
                p=tests.loc[(r.h,name),'p_holm'] if overall else 1
                star='***' if p<.01 else '**' if p<.05 else '*' if p<.1 else ''
                return f"{getattr(r,name+'_gap'):+.3f}"+star
            label=f'{r.h} min' if overall else r.condition
            lines.append(f"| {label} | {r.pairs:,} | {r.assets} | {r.zone_hit:.2f} / {r.ref_hit:.2f} | {gap('hit')} | {r.zone_closer:.2f} / {r.ref_closer:.2f} | {gap('closer')} | {gap('mid')} | {gap('bp')} |")
    table(data[data.panel=='Overall'],True)
    lines.append("""
Stars denote daily adjusted p below 0.10 (*), 0.05 (**) or 0.01 (***). We flip the signs of entire date contributions to the pooled difference, keeping all securities and overlapping minutes together. Holm adjustment covers five horizons and five measures including trade-close distance reduction. No contrast reaches 10% under the separate two-day block check. Sign flips assume independent, sign-symmetric blocks under the null. Ten dates limit inference.

## Conditional results at 15 minutes""")
    for title,g in data.query("h==15 and panel!='Overall'").groupby('panel',sort=False):
        lines.extend(['','### '+title])
        table(g)
    lines.append("""
## Pooled regressions

[Coefficients](convergence_models.csv) describe paired outcome differences within security, date and half-hour cells. Predictors are standardized before constructing interactions and removing cell means. The linear regressions include distance, width, side, spread, volatility, matching discrepancies, volume share, signed depth imbalance, competing volume, same-side competitor count, three-minute persistence, presence of a larger rival and nearest rival side. Interactions combine distance with size and size with persistence. Density is reported separately in the tables because it is mechanically related to share and width. Missing histories are excluded. Slopes describe heterogeneity and carry no significance claims.

[Full numerical results at all horizons](convergence.csv) include speed and closing-trade sensitivity. [Overall tests](convergence_tests.csv) include unadjusted and adjusted probabilities.""")
    (out/'CONVERGENCE_TABLES.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    out=Path(sys.argv[1])
    run(prepare(pd.read_parquet(out/'pairs.parquet')),out)
    render(out)
