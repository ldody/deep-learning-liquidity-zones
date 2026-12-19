"""Rank first-passage outcomes separately from excess over matched intervals."""
from pathlib import Path
import sys
import pandas as pd

M={'at100':'Reach','best':'Progress','multi_ticks':'Speed','multi_eff':'Efficiency'}


def rank(out):
    x=pd.read_csv(out/'passage_combinations.csv.gz',low_memory=False)
    fields=list(x.columns[:10])
    names=['far|near','small|large','low density|dense','interrupted|persistent',
           'other or tied|own deeper','low volatility|high volatility','nonleader|leader',
           'unblocked|intervening','no same rival|same rival','no opposite rival|opposite rival']
    overall=x[x[fields].eq('*').all(axis=1)].sort_values('h')
    assert overall.h.tolist()==[1,5,15,30,60]
    x=x[(x.days==10)&(x.assets>=10)&(x.pairs>=500)&(x[fields]!='*').any(axis=1)].copy()
    for k in M:
        x[k+'_gap']=x['zone_'+k]-x['ref_'+k]
        for v in ['zone_'+k,k+'_gap']:
            values=x[v].where(x.multi>=100) if k.startswith('multi') else x[v]
            x[v+'_rank']=values.groupby(x.h).rank(ascending=False,method='min')
    x['positive_all']=(x.multi>=100)&(x[[k+'_gap' for k in M]]>0).all(axis=1)
    x['conditions']=[', '.join(n.split('|')[int(v)] for n,v in zip(names,row) if v!='*') for row in x[fields].values]
    keep=['h','conditions','pairs','assets','multi','positive_all']
    for k in M:
        keep.extend(['zone_'+k,'ref_'+k,k+'_gap','zone_'+k+'_rank',k+'_gap_rank'])
    x[keep].to_csv(out/'path_ranks.csv.gz',index=False,float_format='%.7g',compression={'method':'gzip','compresslevel':2,'mtime':0})
    lines=['# Which paths reach the zone quickly and directly?', '',
           'Each cell gives zone / matched control. Reach includes crossings. Progress is mean maximum convergence. Speed and efficiency require both paths to arrive after minute one. Speed is in ticks per minute. All other outcomes are percentages. The screen requires 500 pairs, ten assets and all ten dates. Speed and efficiency rankings also require 100 paired multi-minute arrivals. These exploratory cutoffs do not guarantee precision.',
           '', 'Near means at or below historical median midpoint distance. Large and dense exceed historical medians. Leader means largest assigned volume in the book, including ties. Own deeper means greater total depth on the focal side. Rival flags concern nearby zones. Unblocked means no closer same-side zone. Interrupted means at least one missing overlap over three observed minutes. Unlisted conditions are unrestricted.',
           '', '[Download all ranks](path_ranks.csv.gz) or [review the path definitions](FIRST_PASSAGE.md). Each metric has a raw and a control-adjusted rank within horizon. Overlapping groups share observations. Positive gaps on every metric are descriptive and selected after examining the data. Speed depends on distance and time. Conditioning on both arrivals excludes unsuccessful paths.']
    def cells(r):
        result=[]
        for k in M:
            conditional=k.startswith('multi')
            if conditional and r.multi==0:
                result.append('No eligible pairs')
            else:
                flag=' (small sample)' if conditional and r.multi<100 else ''
                result.append(f"{r['zone_'+k]:.2f} / {r['ref_'+k]:.2f}"+flag)
        return ' | '.join(result)
    lines.extend(['','## Global results across horizons','',
        'All matched pairs with complete candle follow-up enter reach and maximum progress. Multi counts pairs where both paths reached or crossed after minute one and within the horizon. A one-step path has 100% efficiency by construction. No eligible pairs means Multi is zero. Small sample means 1 to 99 such pairs. These estimates are shown for context and excluded from speed and efficiency rankings.',
        '', '| Minutes | Assets | Pairs | Multi | Reach (%) | Progress (%) | Speed (ticks/min) | Efficiency (%) |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for _,r in overall.iterrows():
        lines.append(f'| {r.h} | {r.assets} | {r.pairs:,} | {r.multi:,} | '+cells(r)+' |')
    lines.append('')
    def distinct(g):
        return g.drop_duplicates(['pairs','assets','multi',*[v+'_'+k for k in M for v in ['zone','ref']]])
    lines.append('Displayed leaderboards collapse identical counts and outcome profiles. The downloadable table retains every filter and ties.')
    def show(title,g):
        lines.extend(['','### '+title,'','| Conditions | Pairs | Multi | Reach | Progress | Speed | Efficiency |','|---|---:|---:|---:|---:|---:|---:|'])
        for _,r in g.iterrows():
            lines.append(f"| {r.conditions} | {r.pairs:,} | {r.multi:,} | "+cells(r)+' |')
    for h in (15,1,5,30,60):
        g=x[x.h==h]
        joint=g[g.positive_all]
        lines.extend(['',f'## {h} minutes','',f'{len(joint):,} of {(g.multi>=100).sum():,} eligible groups have positive gaps on all four measures.' if h>1 else 'Multi-minute comparisons require longer follow-up.'])
        show('Nearby leaders on the deeper side',g[g.conditions.eq('near, own deeper, leader')])
        if len(joint):
            show('Highest reach among groups with four positive gaps',distinct(joint).nlargest(5,'zone_at100'))
        for k,name in M.items():
            if h==1 and k.startswith('multi'):continue
            pool=g if not k.startswith('multi') else g[g.multi>=100]
            show(name+' leaders',distinct(pool).nlargest(3,'zone_'+k))
            show('Largest excess in '+name.lower(),distinct(pool).nlargest(3,k+'_gap'))
    (out/'PATH_RANKINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    rank(Path(sys.argv[1]))
