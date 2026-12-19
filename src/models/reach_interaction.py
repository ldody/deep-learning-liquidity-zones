"""Exploratory five-minute matched contact and waiting-time contrasts."""
import pandas as pd
from structure_report import paired, adjust


def analyze(pairs, out):
    x = pairs.loc[(pairs.lag == 1) & (pairs.minute.dt.minute % 5 == 0)
                  & (pairs.follow >= 5)].copy()
    x['day'] = x.minute.dt.date
    for name in ['real', 'ctrl']:
        hit = x[name].between(1, 5)
        x[name + '_hit'] = hit.astype(float)
        x[name + '_wait'] = x[name].where(hit, 5)
    x['contact'] = x.real_hit - x.ctrl_hit
    x['speed'] = x.ctrl_wait - x.real_wait
    x['n'] = 1
    depth_split(x,out)
    cols = ['real_hit','ctrl_hit','real_wait','ctrl_wait','contact','speed','distance','share']
    daily = x.groupby(['day','near','large'])[cols].mean()
    daily['n'] = x.groupby(['day','near','large']).size()
    assert len(daily) == 40 and x.asset.nunique() == 39
    daily.to_csv(out/'size_distance_days.csv')
    means = daily.groupby(['near','large'])[cols].mean()
    means['n'] = daily.n.groupby(['near','large']).sum()
    means.to_csv(out/'size_distance.csv')
    rows = []
    for outcome in ['contact','speed']:
        cells = daily[outcome].unstack(['near','large'])
        near = cells[True,True] - cells[True,False]
        far = cells[False,True] - cells[False,False]
        contrasts = {'all':x.groupby('day')[outcome].mean(), 'near_large':cells[True,True],
                     'size_near':near, 'size_far':far, 'interaction':near-far}
        for name, diff in contrasts.items():
            result = paired(diff)
            rows.append(dict(outcome=outcome, contrast=name, mean=diff.mean(), days_positive=result['wins'],
                             p=result['p'], block_p=result['block_p']))
    adjust(rows).to_csv(out/'size_distance_tests.csv',index=False)


def depth_split(x, out):
    """Separate the original matched pairs by displayed volume at detection."""
    x = x.copy()
    signed = x.side * x.origin_imbalance
    assert signed.notna().all() and x.side.isin([-1,1]).all()
    x['book_side'] = x.side.map({1:'Bid', -1:'Ask'})
    x['dominant'] = signed > 0
    ties = x[signed == 0]
    ties.groupby(['near','large','book_side']).size().to_csv(out/'depth_ties.csv',header=['n'])
    x = x[signed != 0]
    keys = ['near','large','book_side','dominant']
    matched = (x.origin_imbalance*x.control_imbalance > 0)
    rows = []
    for label, sample in [('original',x),('same_dominance',x[matched])]:
        by = sample.groupby(['day',*keys])
        daily = by[['distance','real_hit','ctrl_hit','contact']].mean()
        daily['n'] = by.size()
        daily['sample'] = label
        rows.append(daily.reset_index())
    days = pd.concat(rows,ignore_index=True)
    days.to_csv(out/'depth_split_days.csv',index=False)
    grouped = days.groupby(['sample',*keys])
    summary = grouped[['distance','real_hit','ctrl_hit','contact']].mean()
    summary['n'] = grouped.n.sum()
    summary['days'] = grouped.size()
    assert len(summary)==32 and summary.days.eq(10).all()
    summary.to_csv(out/'depth_split.csv')
    tests=[]
    for group,g in days.groupby(['sample',*keys[:-1]]):
        gap=g.pivot(index='day',columns='dominant',values='contact')
        tests.append(dict(zip(['sample',*keys[:-1]],group),
                          **paired(gap[True]-gap[False])))
    adjust(tests).to_csv(out/'depth_split_tests.csv',index=False)
