"""Summarize paired zone contacts and corrected structural results."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from structure_report import paired,adjust
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(sys.argv[1])
out=root/'reach'
p=pd.read_parquet(out/'pairs.parquet')
from reach_interaction import analyze
analyze(p,out)
m=pd.read_parquet(out/'minutes.parquet')
s=pd.read_csv(out/'sides.csv').groupby('side').sum(numeric_only=True)
assert len(m)==s.minutes.iloc[0] and m.zones.sum()==s.n.sum()
def table(head,rows):
    return '\n'.join(['| '+' | '.join(head.split('|'))+' |','|'+'---|'*len(head.split('|'))]+
        ['| '+' | '.join(f'{v:.3f}' if isinstance(v,float) else str(v) for v in row)+' |' for row in rows])
x=m.dropna(subset=['eval_cluster','eval_1m','eval_5m','eval_15m'])
curve=x.groupby(['day','asset'])[['eval_cluster','eval_1m','eval_5m','eval_15m']].mean().groupby('day').mean()*100
curve.to_csv(out/'persistence.csv')
v=curve.mean().values
r=pd.read_csv(root/'report/ranking_comparison.csv')
w=pd.read_csv(root/'adjusted_wf/folds.csv')
j=w[(w.rule=='joint')&(w.objective=='eval_cluster')]
assert len(j)==20 and (j.setting=='gmm_k10_diag').all() and (j['mode']=='guarded').all()
review=(root/'review/REVIEW.md').read_text(encoding='utf8')
review=review.split('The daily archive lacks')[0].replace('## Reviewer robustness analysis','## Supplementary reviewer checks').replace('### Persistence of the original intervals','### Supplementary unadjusted concentration of the original intervals')
review+='[Asset-day data](asset_days.csv) | [Paired tests](paired.csv)\n'
(root/'review/REVIEW.md').write_text(review,encoding='utf8')
side_rows=[]
for k,n in [(1,'Bid'),(-1,'Ask')]:
    a=s.loc[k]
    side_rows.append([n,int(a.n),a.n/a.minutes,a.width/a.n,a.distance_ticks/a.n,a.density/a.n,100*a.coverage/a.minutes])
fold=j[j.strategy=='rolling']
assert np.allclose(fold.test_eval,j[j.strategy=='expanding'].test_eval)
h1=['# H1 | Liquidity-zone identification, corrected October panel',
'**H1 receives partial support.** The ten-component diagonal Gaussian mixture (GMM) with guarded merging was selected in all ten rolling windows and all ten expanding windows under adjusted Eval. Both designs tested the same dates. The unrestricted single-price benchmark achieved higher concentration with about three times as many intervals. We retain guarded GMM as a compact target for reconstruction. The evidence establishes consistency within October but leaves significance against a randomized book untested.',
'## Panel and validation',
f'Export 120875 contains all 39 securities on all 22 dates. Every asset-day reproduced the exported count, ELC and adjusted Eval from the corrected report. The test period covers 18-31 October 2023, {len(m):,} retained minutes, {int((~m.valid).sum())} invalid fits and {int(m.zones.sum()):,} retained intervals. Invalid fits contribute zero detections to the structural summaries and are excluded from contact matching. The correction restored 16 missing asset-days and {len(m)-176502:,} test minutes. Relative to run 120730 the winner stayed the same and its mean adjusted Eval moved from 24.098 to {100*j.test_eval.mean():.3f} points.',
'## Figure 2 | All configurations ordered by Guarded Eval',
'![Filter and Guarded adjusted Eval](report/ranking_comparison.png)',
'[Vector figure](report/ranking_comparison.pdf) | [Complete ranking](report/ranking_comparison.csv) | [Fold selections](adjusted_wf/folds.csv)',
'The ranking averages minute-level ELC multiplied by the unaffected fraction of eligible clusters, with equal weights across available assets within day and across days. The single-price reference is evaluated separately. Full merging was excluded from the comparison.',
table('Window|Selection objective|Setting|Rule|Folds|Test Eval',[[a,b,c,e,len(g),g.test_eval.mean()*100] for (a,b,c,e),g in w[(w.rule=='joint')&w.objective.isin(['quality','eval_cluster'])].groupby(['strategy','objective','setting','mode'])]),
'**Why the overlap adjustment matters.** Selecting on ELC alone favored Filter. Its mean ELC was 24.538 points versus 24.466 for Guarded. After multiplying each minute by the unaffected share of eligible groups, the ordering reversed. Guarded led by 0.200 points. The 2.413% incidence below measures minutes containing any eligible overlap. It is a different denominator from the fraction of groups affected within each minute.\n\n**Comparison across families.** The highest Guarded Eval in each family was 24.309 for diagonal GMM (10 components), 22.825 for K-means (10 groups), 22.743 for OPTICS (3 samples, xi 0.05), 22.484 for HDBSCAN (size 3, 2 samples) and 19.144 for DBSCAN (radius 1.1, 2 samples). The second-ranked individual setting was diagonal GMM with eight components at 22.866 points. These are fixed-setting test summaries. The walk-forward choices above used only earlier sessions.',
'## Table 2 | Zone characterization',
table('Side|Intervals|Per minute|Width ticks|Midpoint to nearest edge, ticks|Relative density|Side volume covered %',side_rows),
'Width, distance and density are interval-weighted. Counts and enclosed side volume average over all retained minutes. The two sides use distinct volume denominators.',
'### Exact adjusted persistence',
f'For {len(x):,} minutes with all three horizons observed, hold the original boundaries and original overlap weight fixed. Multiply future ELC by this weight before aggregation. Future volume is measured in the initial price range. Equal-weight asset-day means are averaged by date. Persistence measures concentration at those prices, without identifying individual resting orders.',
table('Horizon|Adjusted Eval|Change (pp)|Relative change %',[[h,b,b-v[0],100*(b/v[0]-1)] for h,b in zip(['Detection','+1 min','+5 min','+15 min'],v)]),
'[Daily persistence](reach/persistence.csv) | [H2 matched price convergence](PRICE_CONVERGENCE_RESULTS.md)',
review.replace('](asset_days','](review/asset_days').replace('](paired','](review/paired')]
(root/'CLUSTERING_RESULTS.md').write_text('\n\n'.join(h1),encoding='utf8')

def stats(g,h):
    f=g[g.follow>=h]
    y=f.real.between(1,h).astype(int)
    c=f.ctrl.between(1,h).astype(int)
    dates=(y-c).groupby(f.minute.dt.date).mean()
    blocks=100*dates.values.reshape(5,2).mean(1)
    boot=np.random.default_rng(42).choice(blocks,(20000,5)).mean(1)
    lo,hi=np.percentile(boot,[2.5,97.5])
    return dict(n=len(f),zone=100*y.mean(),control=100*c.mean(),pooled_pp=100*(y-c).mean(),lo=lo,hi=hi,**paired(dates))

def km(g,col):
    t=g[col].to_numpy()
    f=g.follow.to_numpy()
    return 100*(1-np.cumprod([1-((t==h)&(f>=h)).sum()/max(1,((f>=h)&((t<=0)|(t>=h))).sum()) for h in range(1,61)]))

def logit(g):
    f=g[g.follow>=15]
    a=f.real.between(1,15)
    b=f.ctrl.between(1,15)
    sel=a!=b
    X=np.column_stack([np.ones(sel.sum()),f.loc[sel,['close_gap','logvol','imbalance']]])
    y=a[sel].values.astype(float)
    def obj(beta):
        score=X@beta
        return np.mean(np.logaddexp(0,score)-y*score),X.T@(expit(score)-y)/len(y)
    res=minimize(obj,np.zeros(4),jac=True,tol=1e-7)
    assert res.success,res.message
    return [len(y),*np.exp(res.x)]

rows=[]
extra=[]
reg=[]
fig,axes=plt.subplots(1,1,figsize=(7,3.5),layout='constrained',sharey=True)
for ax,lag in zip([axes,None],[1,0]):
    tag='End' if lag else 'Start'
    g=p[p.lag==lag]
    for h in [1,5,15,30,60]:
        rows.append(dict(clock=tag,h=h,**stats(g,h)))
    dt=(g.minute-g.control).dt.total_seconds()/60
    for label,mask in [('Bid',g.side==1),('Ask',g.side==-1),('Earlier controls',dt>0),('Earlier by 16+ min',dt>15),('Close distance within 1 tick',g.close_gap.abs()<=1),('Every 5 min',g.minute.dt.minute%5==0),('Every 15 min',g.minute.dt.minute%15==0)]:
        extra.append(dict(clock=tag,subset=label,**stats(g[mask],15)))
    if not lag: continue
    reg.append(logit(g))
    for col,color,style in [('real','#006b67','-'),('ctrl','#b65025','--')]:
        k=km(g,col)
        curves=np.array([km(q,col) for _,q in g.groupby(g.minute.dt.date)])
        blocks=curves.reshape(5,2,60).mean(1)
        ix=np.random.default_rng(42).integers(5,size=(2000,5))
        low,high=np.percentile(blocks[ix].mean(1),[2.5,97.5],axis=0)
        ax.plot(range(1,61),curves.mean(0),style,color=color,label='Zones' if col=='real' else 'Controls')
        ax.fill_between(range(1,61),low,high,color=color,alpha=.12)
    ax.set_title('Price contact after detection')
    ax.set_xlabel('Subsequent one-minute bars')
    ax.legend(frameon=False)
    ax.spines[['top','right']].set_visible(False)
axes.set_ylabel('Cumulative intersection probability (%)')
for ext in ['png','pdf']:fig.savefig(out/f'reach.{ext}',dpi=180)
df=adjust(rows)
df.to_csv(out/'horizons.csv',index=False)
sens=pd.DataFrame(extra)
sens.to_csv(out/'sensitivity.csv',index=False)
print(df[['clock','h','n','zone','control','mean_pp','lo','hi','p_holm']].round(3))
print(sens[['clock','subset','n','mean_pp']])
print(reg,v)


def show(f,fields):
    return table(fields, f.itertuples(index=False, name=None))
quintiles=[]
for lag,tag in [(1,'End')]:
    sub=p[(p.lag==lag)&(p.follow>=15)]
    for k,g in sub.groupby(pd.qcut(sub.density,5,labels=False)):
        quintiles.append([k+1,len(g),g.density.median(),g.distance.median(),
                          g.real.between(1,15).mean()*100,g.ctrl.between(1,15).mean()*100])
methods="""# H2 | Price convergence methodology

## R2-2.4 and R1-1.4

We test whether a future one-minute price range reaches a zone more often than a matched interval. The unit is a detected interval at a given minute. Repeat appearances count separately. The analysis describes association. A range intersection establishes neither a transaction at that price nor a causal attraction effect.

Use the ten October test dates, one-minute local OHLCV and the fixed guarded diagonal GMM with ten components per side. The book minute is rounded down. The end-stamped candle at t+1 covers book minute t. Follow-up begins with the next candle. The local trade audit matched both high and low in 32,190 of 32,216 common minutes across four securities.

For each valid positive-spread minute from 09:15 onward, reconstruct the midquote in tick coordinates from the nearest zone boundary, side and exported distance. All zones in a minute must imply the same coordinate. Require a positive 15-return rolling standard deviation of log closes. Bid zones must lie strictly below the closing price and ask zones strictly above it.

Translate the interval to a different minute on the same asset and date in the same half-hour clock bin. Preserve side, spread in ticks, tick width and exact midquote-to-boundary distance. Require at least five minutes of separation and a ratio of trailing volatilities between 0.8 and 1.25. The translated interval must lie beyond that close and avoid all retained zones on that side. Select the smallest absolute log volatility difference, breaking ties by earlier time. Require a recoverable midpoint at both times. Controls can repeat and can occur later than the focal minute. This is a retrospective comparison. Earlier-only sensitivities restrict the matched sample after selection. Controls lack an identified overlapping interval but may still have displayed liquidity.

Freeze both price intervals. A hit requires a future high at or above the lower edge and a low at or below the upper edge. A jump entirely across the interval without intersection does not count. Stop paired follow-up at the first missing or nonfinite high or low, before 17:00, or after 60 bars, whichever comes first for either member. Complete-window rates require both full windows even for early hits. This limits the sample and may select more actively traded periods. The Kaplan-Meier curves use all observable time until hit or censoring and assume noninformative censoring conditional on the design.

The focal horizon is 15 minutes. Average contact differences within each date and then weight dates equally. A positive difference means more contacts for detected zones.

For directional attraction, divide each zone’s assigned volume by one plus its midpoint distance in ticks and sum by side. Follow price changes toward the side with the larger sum. See [manuscript methods](../docs/CLUSTERING_METHODS_PAPER.md#liquidity-attraction).
"""
(root/'PRICE_CONVERGENCE.md').write_text(methods,encoding='utf8')
doc=['# H2 | Subsequent price convergence',
'**The 15-minute results do not support a general price-attraction effect.** Zones were reached slightly less frequently than matched intervals. The sign changes in some timing sensitivities. This evidence does not establish repulsion. The local trade audit supports end-labelled candles.',
'[Methods and matching assumptions](PRICE_CONVERGENCE.md) | [H1](CLUSTERING_RESULTS.md)',
'## Table 3 | Matched reach rates',
'Zone and control percentages pool all complete pairs at each horizon. The primary difference gives equal weight to each test date, so it can differ slightly from the subtraction of pooled rates. Bounds are exploratory 95% block-bootstrap limits in percentage points.',
show(df.loc[df.clock=='End',['h','n','zone','control','mean_pp','lo','hi','p_holm','block_p_holm']],'Minutes|Pairs|Zone %|Control %|Daily gap pp|Low|High|Holm p|Block Holm p'),
'The 15-minute complete pairs account for roughly one quarter of all detected intervals. Results apply to that matched subset. No comparison passes the block-adjusted 5% threshold.',
'## Figure 3 | Cumulative intersections with censoring',
'![Date-averaged Kaplan-Meier contact estimates](reach/reach.png)',
'[Vector figure](reach/reach.pdf). Shading shows pointwise descriptive 95% bands. Curves use the available risk sets and thus differ from complete-window percentages.',
'## Conditional logistic analysis at 15 minutes',
table('Discordant pairs|Zone odds ratio|Close gap OR|Log volatility OR|Signed imbalance OR',reg),
'At equal covariate values the estimated contact odds were 4.0% lower for zones. These are descriptive odds differences, distinct from percentage-point differences in contact rates. The paired date tests above address the unadjusted rate differences.',
'## Sensitivity to direction and repeated observations',
show(sens.loc[sens.clock=='End',['subset','n','mean_pp','wins']],'Subset|Pairs|Daily gap pp|Positive dates'),
'The 15-minute clock subsample changes the sign. This subsample uses only minute marks 00, 15, 30 and 45. It changes time composition as well as spacing. The earlier-by-16 subset avoids overlap between paired 15-minute outcome windows.',
'## Density quintiles at 15 minutes',
table('Quintile|Pairs|Median relative density|Median distance ticks|Zone %|Control %',quintiles),
'Quintiles are descriptive within each matched sample. Density and distance can co-vary. These rows do not identify a causal density effect.',
'[Full horizon tests](reach/horizons.csv) | [Subset checks](reach/sensitivity.csv)']
doc.append('[Supplementary distance, arrival and movement tests](reach/paths.csv) use complete 15-minute windows. See the [path methodology](../docs/CLUSTERING_METHODS_PAPER.md#subsequent-price-convergence) and [Table S1](CLUSTERING_PAPER_APPENDIX.md#supplementary-analyses-of-contact-timing).')
doc.append('[Five-minute size and distance analysis](CLUSTERING_PAPER_APPENDIX.md#does-size-matter-more-near-the-market) · [Daily observations](reach/size_distance_days.csv) · [Interaction tests](reach/size_distance_tests.csv).')
doc.append('[Discrete-time hazard model](CLUSTERING_PAPER_APPENDIX.md#does-current-zone-visibility-predict-first-contact) · [Specification](CLUSTERING_PAPER_APPENDIX.md#a6-discrete-time-first-contact) · [Daily coefficients](reach/hazard_days.csv)')
doc.append('[Directional attraction](../docs/CLUSTERING_RESULTS_PAPER.md#directional-attraction) compares closing trades with quote midpoints. [Numerical results](reach/attraction.csv).')
(root/'PRICE_CONVERGENCE_RESULTS.md').write_text('\n\n'.join(doc),encoding='utf8')
