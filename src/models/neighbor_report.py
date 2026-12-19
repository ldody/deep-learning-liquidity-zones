"""Matched contact by contemporaneous zone configuration."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from conditional_contact import prepare, groups, test, adjust, HORIZONS


def panels(x):
    near = x.near
    count = x.near_same + x.near_opp
    local = near & (count > 0)
    leader = x.near_rank == 1
    layout = (x.near_same > 0).astype(int) + 2*(x.near_opp > 0)
    labels = ['alone','same only','opposite only','both']
    yield 'Nearby layout', near, layout, labels
    yield 'Local volume', local, leader, ['smaller','largest']
    yield 'Local rank', local, x.near_rank.clip(upper=3)-1, ['first','second','third or lower']
    yield 'Local same-side volume', near & (x.near_same>0), x.focal_mass>=x.near_side_max, ['smaller','largest']
    yield 'Nearby rivals', near, count.clip(upper=3), ['none','one','two','three or more']
    yield 'Book rank', x.mass_rank>0, x.mass_rank.clip(upper=3)-1, ['first','second','third or lower']
    yield 'Intervening zone', near | ~near, (x.inner_count>0).astype(int)+(x.inner_max>x.focal_mass), ['none','no larger','larger']
    yield 'Closer sides', near | ~near, (x.inner_count>0).astype(int)+2*(x.opp_closer>0), ['neither',*labels[1:]]
    for title, col in [('Nearest interval',x.rival_nearest), ('Largest rival',x.rival_largest), ('Closest rival to midpoint',x.rival_market)]:
        yield title, col!=0, col>0, ['opposite','same']
    for title, code, names in [
        ('layout',layout,labels),('distance',x.q_distance-1,['Q1','Q2']),
        ('density',x.dense,['low','high']),('side',x.bid,['ask','bid']),
        ('persistence',x.persist3,['no','yes']),
        ('nearest interval',x.rival_nearest>0,['opposite','same']),
        ('largest rival',x.rival_largest>0,['opposite','same']),
        ('total zoned volume',x.zone_heavy,['other or tied','own']),
        ('full depth',x.book_heavy,['other or tied','own'])]:
        yield 'Local volume by '+title, local & code.notna(), 2*code+leader, [
            name+' / '+rank for name in names for rank in ('smaller','largest')]
    yield 'Relative to largest nearby rival', local, np.searchsorted(
        [.5,1,2],x.focal_mass/np.maximum(x.near_max,1e-12),side='right'), ['below 0.5','0.5 to <1','1 to <2','2 or more']


def calculate(p,out):
    rows,tests=[],[]
    for step in (1,5,15):
        for h in HORIZONS:
            x=p[(p.minute.dt.minute%step==0)&(p.follow>=h)].copy()
            x['zone']=100.*x.real.between(1,h)
            x['control']=100.*x.ctrl.between(1,h)
            x['gap']=x.zone-x.control
            fields=['day','asset','zone','control','gap']
            for title,mask,code,names in panels(x):
                sub=x.loc[mask,fields].copy()
                sub['cell']=np.asarray(code)[mask].astype(int)
                daily,g=groups(sub,['cell'])
                g['condition']=[names[i] for i in g.cell]
                rows.append(g.assign(panel=title,step=step,h=h))
                if step==1 and h==15 and title in ('Local volume','Nearest interval','Largest rival','Closest rival to midpoint','Local same-side volume'):
                    d=daily.gap.unstack()
                    tests.append(test(d[1]-d[0],panel=title,comparison=names[1]+' minus '+names[0]))
    data=pd.concat(rows,ignore_index=True)
    data.to_csv(out/'neighbors.csv',index=False)
    stats=adjust(tests)
    stats.to_csv(out/'neighbor_tests.csv',index=False)
    return data,stats


def report(out):
    data=pd.read_csv(out/'neighbors.csv')
    grid=pd.read_csv(out/'conditional_grid.csv')
    stats=pd.read_csv(out/'neighbor_tests.csv')
    base=pd.read_csv(out/'conditional_summary.csv').set_index(['step','h'])
    for key,g in data[data.panel=='Book rank'].groupby(['step','h']):
        assert g.pairs.sum()==base.loc[key,'pairs']
    main=data.query('step==1 and h==15')
    assert len(grid)==40 and len(base)==15
    lines=["""# Conditional contact tables

Guarded diagonal GMM with 10 components, 39 securities, 18-31 October 2023. At each minute we follow the original interval for 15 minutes. We require complete follow-up for both members of the pair. A contact occurs when a subsequent candle range intersects the interval.

Rates average the within-date percentages equally across represented dates. Counts pool pairs and count distinct securities. A positive gap means the detected interval was reached more often than its control. Gaps use unrounded rates. Each panel reuses observations, so counts should only be added within a panel.

## Figure 4 in numbers

Q1 to Q4 run from low to high using each security's first twelve sessions. Distance runs from nearest to farthest. Size is the share of same-side volume. Density compares volume per tick with average volume per tick on that side. Persistence requires same-side overlap with the focal interval in each of the prior three minutes. Missing histories are excluded from that panel."""]
    def table(title,g,labels):
        lines.extend(['','### '+title,'','| Condition | Pairs | Assets | Days | Zone % | Control % | Gap (pp) |',
                      '|---|---:|---:|---:|---:|---:|---:|'])
        for label,r in zip(labels,g.itertuples()):
            lines.append(f'| {label} | {r.pairs:,} | {r.assets} | {r.days} | {r.zone:.2f} | {r.control:.2f} | {r.gap:+.2f} |')
    for title,g in grid.groupby('panel',sort=False):
        persistent=title=='Persistence'
        labels=[f'Q{int(r.row)} / '+(('yes' if r.col else 'no') if persistent else f'Q{int(r.col)}') for r in g.itertuples()]
        table(('Size / persistence' if persistent else 'Distance / '+title.lower()),g,labels)
    lines.append("""
## Competing zones

The focal zone is the one being followed. Rivals are all other retained zones in the same security and minute, including those without their own matched control. Same and opposite refer to the focal bid or ask side. Nearby means the distance from midpoint to the closest edge is at most the historical median for that security.

Nearby layout and rival counts require a nearby focal zone. Local rankings also require at least one nearby rival. The same-side ranking requires a nearby rival on that side. Rank counts strictly larger assigned volumes plus one, allowing shared first place. The volume ratio divides focal volume by the largest nearby rival volume.

Book rank, intervening zones and closer sides use all focal zones. An intervening zone is on the same side and closer to the midpoint. Larger means at least one such zone exceeds focal volume. The nearest interval minimizes edge-to-edge separation. The closest rival to midpoint minimizes its own edge distance to the midpoint. The largest rival maximizes assigned volume. These three measures search the entire book excluding the focal zone and omit observations without rivals. Ties favor higher volume, then proximity to midpoint, then export order.

Crossed panels give the condition first and local volume rank second. High density exceeds the historical median. Own means the focal side holds strictly more volume, measured across retained zones or the full book as indicated. Controls inherit the focal category. Matching does not balance rival configurations. Differences between groups can reflect other features of the book.""")
    for title,g in main.groupby('panel',sort=False):
        table(title,g,g.condition)
    lines.extend(['','## Exploratory contrasts','','Each estimate subtracts the second group gap from the first. Two-sided sign flips use ten daily differences or five successive two-day averages. Holm adjustment covers these five contrasts separately for each time grouping. Stars denote adjusted p below 0.10 (*), 0.05 (**) or 0.01 (***). Individual descriptive cells were not tested.','',
                  '| Panel | Comparison | Difference (pp) | Positive days | Daily adjusted p | Block adjusted p |','|---|---|---:|---:|---:|---:|'])
    def mark(p):
        return f'{p:.3f}'+('***' if p<.01 else '**' if p<.05 else '*' if p<.1 else '')
    for r in stats.itertuples():
        lines.append(f'| {r.panel} | {r.comparison} | {r.delta_pp:+.3f} | {r.positive_days}/10 | {mark(r.p_holm)} | {mark(r.block_p_holm)} |')
    lines.extend(['','[All neighborhood rows](neighbors.csv) include sampling intervals (step) of 1, 5 and 15 minutes and follow-up horizons (h) of 1, 5, 15, 30 and 60 minutes. Longer horizons can have fewer assets. [Figure values](conditional_grid.csv) and [contrast tests](neighbor_tests.csv) retain full precision.'])
    lines.extend(['','[Compare contact with endpoint convergence in every group](CONVERGENCE_TABLES.md).'])
    (out/'CONTACT_TABLES.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    out=Path(sys.argv[1])
    calculate(prepare(pd.read_parquet(out/'pairs.parquet')),out)
    report(out)
