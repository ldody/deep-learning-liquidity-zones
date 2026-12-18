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
'**Decision.** Retain the ten-component diagonal Gaussian mixture with guarded merging as the clustering target. It won every rolling and expanding fold among the 32 settings under two rules. The ten test dates are shared. These results support stable identification, while statistical significance against a randomized order book remains untested.',
'## Panel and validation',
f'Export 120875 contains all 39 securities on all 22 dates. Every asset-day reproduced the exported count, ELC and adjusted Eval from the corrected report. The test period covers 18-31 October 2023, {len(m):,} retained minutes, {int((~m.valid).sum())} invalid fits and {int(m.zones.sum()):,} retained intervals. Invalid fits contribute zero detections to the structural summaries and are excluded from contact matching. The correction restored 16 missing asset-days and {len(m)-176502:,} test minutes. Relative to run 120730 the winner stayed the same and its mean adjusted Eval moved from 24.098 to {100*j.test_eval.mean():.3f} points.',
'## Figure 2 | All configurations ordered by Guarded Eval',
'![Filter and Guarded adjusted Eval](report/ranking_comparison.png)',
'[Vector figure](report/ranking_comparison.pdf) | [Complete ranking](report/ranking_comparison.csv) | [Fold selections](adjusted_wf/folds.csv)',
'The ranking averages minute-level ELC multiplied by the unaffected fraction of eligible clusters, with equal weights across available assets within day and across days. The single-price reference is evaluated separately. Full merging was excluded from the comparison.',
table('Window|Selection objective|Setting|Rule|Folds|Test Eval',[[a,b,c,e,len(g),g.test_eval.mean()*100] for (a,b,c,e),g in w[(w.rule=='joint')&w.objective.isin(['quality','eval_cluster'])].groupby(['strategy','objective','setting','mode'])]),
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
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained',sharey=True)
for ax,lag in zip(axes,[1,0]):
    tag='End' if lag else 'Start'
    g=p[p.lag==lag]
    for h in [1,5,15,30,60]:
        rows.append(dict(clock=tag,h=h,**stats(g,h)))
    dt=(g.minute-g.control).dt.total_seconds()/60
    for label,mask in [('Bid',g.side==1),('Ask',g.side==-1),('Earlier controls',dt>0),('Earlier by 16+ min',dt>15),('Close distance within 1 tick',g.close_gap.abs()<=1),('Every 5 min',g.minute.dt.minute%5==0),('Every 15 min',g.minute.dt.minute%15==0)]:
        extra.append(dict(clock=tag,subset=label,**stats(g[mask],15)))
    reg.append([tag,*logit(g)])
    for col,color,style in [('real','#006b67','-'),('ctrl','#b65025','--')]:
        k=km(g,col)
        curves=np.array([km(q,col) for _,q in g.groupby(g.minute.dt.date)])
        blocks=curves.reshape(5,2,60).mean(1)
        ix=np.random.default_rng(42).integers(5,size=(2000,5))
        low,high=np.percentile(blocks[ix].mean(1),[2.5,97.5],axis=0)
        ax.plot(range(1,61),curves.mean(0),style,color=color,label='Zones' if col=='real' else 'Controls')
        ax.fill_between(range(1,61),low,high,color=color,alpha=.12)
    ax.set_title(tag+'-labelled bars')
    ax.set_xlabel('Subsequent one-minute bars')
    ax.legend(frameon=False)
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Cumulative intersection probability (%)')
for ext in ['png','pdf']:fig.savefig(out/f'reach.{ext}',dpi=180)
df=adjust(rows)
df.to_csv(out/'horizons.csv',index=False)
sens=pd.DataFrame(extra)
sens.to_csv(out/'sensitivity.csv',index=False)
print(df[['clock','h','n','zone','control','mean_pp','lo','hi','p_holm']].round(3))
print(sens[['clock','subset','n','mean_pp']])
print(reg,v)


def show(f,fields):
    return table(fields, f.values)
quintiles=[]
for lag,tag in [(1,'End'),(0,'Start')]:
    sub=p[(p.lag==lag)&(p.follow>=15)]
    for k,g in sub.groupby(pd.qcut(sub.density,5,labels=False)):
        quintiles.append([tag,k+1,len(g),g.density.median(),g.distance.median(),
                          g.real.between(1,15).mean()*100,g.ctrl.between(1,15).mean()*100])
methods="""# H2 | Price convergence methodology

## R2-2.4 and R1-1.4

We test whether a future one-minute price range reaches a zone more often than a matched interval. The unit is a detected interval at a given minute. Repeat appearances count separately. The analysis describes association. A range intersection establishes neither a transaction at that price nor a causal attraction effect.

Use the ten October test dates, one-minute local OHLCV and the fixed guarded diagonal GMM with ten components per side. The book minute is rounded down. For end labels, the candle stamped t+1 describes minute t. For start labels use the stamp t. Begin follow-up with the next candle in each case. Confirm the vendor convention before selecting a primary clock.

For each valid positive-spread minute from 09:15 onward, reconstruct the midquote in tick coordinates from the nearest zone boundary, side and exported distance. All zones in a minute must imply the same coordinate. Require a positive 15-return rolling standard deviation of log closes. Bid zones must lie strictly below the closing price and ask zones strictly above it.

Translate the interval to a different minute on the same asset and date in the same half-hour clock bin. Preserve side, spread in ticks, tick width and exact midquote-to-boundary distance. Require at least five minutes of separation and a ratio of trailing volatilities between 0.8 and 1.25. The translated interval must lie beyond that close and avoid all retained zones on that side. Select the smallest absolute log volatility difference, breaking ties by earlier time. Require a recoverable midpoint at both times. Controls can repeat and can occur later than the focal minute. This is a retrospective comparison. Earlier-only sensitivities restrict the matched sample after selection. Controls lack an identified overlapping interval but may still have displayed liquidity.

Freeze both price intervals. A hit occurs if a future bar's high reaches the lower boundary and its low reaches the upper boundary from above or below, i.e. high >= lower and low <= upper. Stop paired follow-up at the first missing or nonfinite high or low, before 17:00, or after 60 bars, whichever comes first for either member. Complete-window rates require both full windows even for early hits. This limits the sample and may select more actively traded periods. The Kaplan-Meier curves use all observable time until hit or censoring and assume noninformative censoring conditional on the design.

The proposed primary horizon is 15 minutes. Report the other four horizons and both clocks for sensitivity. Aggregate paired differences within date, weighting each date equally. Flip signs on ten daily differences and on five successive two-day means for two-sided exploratory tests. Apply Holm correction across ten clock-horizon tests separately for each inference method. Descriptive percentile intervals resample five two-day blocks 20,000 times with seed 42. Bands on the curves use 2,000 draws of date-block means. Five blocks give coarse inference. Overlapping windows, repeated controls and selection of the model on the same month limit generalization.

For a complementary paired conditional logistic model at 15 minutes, retain discordant pairs. Regress the indicator that only the real zone was reached on an intercept and within-pair differences in close-to-edge distance (local ticks), log volatility and side-signed book imbalance. The exponentiated intercept estimates the zone odds ratio at equal covariates. Asset, date, half-hour, width, side, spread and midquote distance are matched by construction. Coefficients are descriptive. No independent-pair standard errors are assumed.
"""
(root/'PRICE_CONVERGENCE.md').write_text(methods,encoding='utf8')
doc=['# H2 | Subsequent price convergence',
'**The 15-minute results do not support a general price-attraction effect.** Zones were reached slightly less frequently than matched intervals under both candle conventions. The sign changes in some timing sensitivities. This evidence does not establish repulsion. The timestamp convention remains unresolved.',
'[Methods and matching assumptions](PRICE_CONVERGENCE.md) | [H1](CLUSTERING_RESULTS.md)',
'## Table 3 | Matched reach rates',
'Zone and control percentages pool all complete pairs at each horizon. The primary difference gives equal weight to each test date, so it can differ slightly from the subtraction of pooled rates. Bounds are exploratory 95% block-bootstrap limits in percentage points.',
show(df[['clock','h','n','zone','control','mean_pp','lo','hi','p_holm','block_p_holm']],'Bar label|Minutes|Pairs|Zone %|Control %|Daily gap pp|Low|High|Holm p|Block Holm p'),
'The 15-minute complete pairs account for roughly one quarter of all detected intervals. Results apply to that matched subset. No comparison passes the block-adjusted 5% threshold. The short-horizon sign depends on the candle clock. Do not choose the clock by its favorable result.',
'## Figure 3 | Cumulative intersections with censoring',
'![Date-averaged Kaplan-Meier contact estimates](reach/reach.png)',
'[Vector figure](reach/reach.pdf). Shading shows pointwise descriptive 95% bands. Curves use the available risk sets and thus differ from complete-window percentages.',
'## Conditional logistic analysis at 15 minutes',
table('Bar label|Discordant pairs|Zone odds ratio|Close gap OR|Log volatility OR|Signed imbalance OR',reg),
'Both adjusted zone odds ratios are below one. Treat these as descriptive sensitivity estimates. The paired date tests above address the unadjusted rate differences.',
'## Sensitivity to direction and repeated observations',
show(sens[['clock','subset','n','mean_pp','wins']],'Bar label|Subset|Pairs|Daily gap pp|Positive dates'),
'The 15-minute clock subsample changes the sign under both conventions. This subsample uses only minute marks 00, 15, 30 and 45. It changes time composition as well as spacing. The earlier-by-16 subset avoids overlap between paired 15-minute outcome windows.',
'## Density quintiles at 15 minutes',
table('Bar label|Quintile|Pairs|Median relative density|Median distance ticks|Zone %|Control %',quintiles),
'Quintiles are descriptive within each matched sample. Density and distance can co-vary. These rows do not identify a causal density effect.',
'[Full horizon tests](reach/horizons.csv) | [Subset checks](reach/sensitivity.csv)']
(root/'PRICE_CONVERGENCE_RESULTS.md').write_text('\n\n'.join(doc),encoding='utf8')
