"""H2: refresh competing zone weights on a common one-minute quote path."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from zone_joint import field
from zone_attraction import midpoint
from structure_report import sign_p, adjust

STEPS=(1,5,15)


def path_scores(side, prices):
    # Input rows contain 15 decisions followed by a terminal price.
    r=1e4*np.diff(np.log(prices),axis=1)
    return {h:(np.repeat(side[:,::h],h,axis=1)*r).sum(axis=1) for h in STEPS}


def build(m,z,a):
    mid=midpoint(m,z,a)
    x=m.set_index('minute').sort_index().join(field(z))
    x['mid']=mid
    x['direction']=np.sign(x.net).where(x.valid & (x.spread>0) & x.net.ne(0))
    x.loc[x.spread<=0,'mid']=np.nan
    # Positive direction corresponds to the ask (export side -1).
    w=z.mass/(np.sqrt(z.width)*(1+z.distance_ticks+(z.width-1)/2))
    pool=z.assign(weight=w).loc[z.side.eq(-z.minute.map(x.direction))]
    target=pool.sort_values(['minute','weight','distance_ticks','lower'],
                            ascending=[True,False,True,True]).drop_duplicates('minute')
    x['edge']=target.assign(edge=target.upper.where(target.side.eq(1),target.lower)).set_index('minute').edge
    x=x.join(target.set_index("minute")[["lower","upper"]])
    starts=x.index[(x.index.minute%15==0)&(x.index.hour>=9)&(x.index.hour<17)]
    def grid(col,n):
        return np.column_stack([x[col].reindex(starts+pd.Timedelta(minutes=i)) for i in range(n)])
    prices=grid('mid',16)
    signals=grid('direction',15)
    good=np.isfinite(prices).all(1)&np.isfinite(signals).all(1)
    starts=starts[good]
    prices,signals=prices[good],signals[good]
    blocks=pd.DataFrame(path_scores(signals,prices),index=starts)
    blocks['day']=starts.normalize()
    blocks['asset']=a.ISIN
    records=[]
    for step in STEPS:
        minutes=pd.DatetimeIndex(np.concatenate([(starts+pd.Timedelta(minutes=i)).values
                                                 for i in range(0,15,step)]))
        now=x.loc[minutes]
        prior=minutes-pd.Timedelta(minutes=step)
        prev=x.direction.reindex(prior).to_numpy()
        future=np.column_stack([x.mid.reindex(minutes+pd.Timedelta(minutes=k))
                                for k in range(1,step+1)])
        side=now.direction.to_numpy()
        move=side*1e4*np.log(future[:,-1]/now.mid.to_numpy())
        offset=side*(now.edge-now.mid).to_numpy()
        assert (offset>0).all()
        hit=(side[:,None]*(future-now.edge.to_numpy()[:,None])>=0).any(axis=1)
        eligible=(prior.hour>=9)&(minutes.normalize()==prior.normalize())&np.isfinite(prev)
        prior_move = prev*(now.mid.to_numpy()-x.mid.reindex(prior).to_numpy())
        end_gap = np.maximum.reduce([now.lower.to_numpy()-future[:,-1],
                                     future[:,-1]-now.upper.to_numpy(),np.zeros(len(now))])
        records.append(pd.DataFrame(dict(day=minutes.normalize(),asset=a.ISIN,step=step,
            switched=side!=prev,prior_aligned=prior_move>0,closer=100.*(end_gap<offset-1e-8),move=move,toward=100.*(move>0),away=100.*(move<0),
            flat=100.*(move==0),hit=100.*hit,edge_bp=1e4*offset/now.mid.to_numpy()))[eligible])
    return blocks,pd.concat(records)


def run(root):
    out=root/'reach'
    out.mkdir(exist_ok=True)
    days=sorted(pd.read_csv(root/'report/daily.csv',usecols=['day']).day.unique())[12:]
    paths,events=[],[]
    for a in pd.read_csv('data/assets.csv').itertuples():
        folder=root/a.ISIN
        m=pd.read_parquet(folder/'minutes.parquet')
        z=pd.read_parquet(folder/'zones.parquet')
        blocks,e=build(m[m.minute>=days[0]],z[z.minute>=days[0]],a)
        paths.append(blocks)
        events.append(e)
    paths=pd.concat(paths)
    events=pd.concat(events)
    assert paths.asset.nunique()==39 and paths.day.nunique()==10
    daily=paths.groupby('day')[list(STEPS)].mean()
    daily['n']=paths.groupby('day').size()
    daily.to_csv(out/'refresh_days.csv')
    # For unchanged dominance, a reversal moves away from the still-dominant side.
    ref=events[~events.switched & events.prior_aligned]
    ref_by=ref.groupby(['day','step'])
    rev=events[events.switched & events.prior_aligned]
    by=rev.groupby(['day','step'])
    reversal=by[['toward','away','flat','hit','closer','move']].mean()
    reversal['n']=by.size()
    reversal['stable_reversal']=ref_by.away.mean()
    reversal['stable_n']=ref_by.size()
    assert len(reversal)==30
    reversal.to_csv(out/'reversal_days.csv')
    grouped=events.groupby(['day','step','switched'])
    summary=grouped[['move','toward','away','flat','hit','edge_bp','closer']].mean()
    summary['n']=grouped.size()
    assert len(summary)==60
    summary.to_csv(out/'switch_days.csv')
    agg=summary.groupby(['step','switched']).mean()
    agg['n']=summary.n.groupby(['step','switched']).sum()
    agg.to_csv(out/'switch.csv')
    rows=[]
    def add(term,h,v):
        b=v.to_numpy()
        assert len(b)==10 and np.isfinite(b).all()
        rows.append(dict(term=term,step=h,mean_bp=b.mean(),positive_days=(b>0).sum(),
                         p=sign_p(b),block_p=sign_p(b.reshape(5,2).mean(1))))
    for h in STEPS:
        add('path',h,daily[h])
        if h!=15:
            add('gain_vs_frozen',h,daily[h]-daily[15])
        cond=summary.xs(h,level='step').move.unstack()
        add('switch',h,cond[True])
        add('switch_minus_stable',h,cond[True]-cond[False])
    contrasts=[]
    for h,g in reversal.groupby(level='step'):
        diff=(g.toward-g.stable_reversal).to_numpy()
        contrasts.append(dict(step=h,delta_pp=diff.mean(),positive_days=(diff>0).sum(),
                              p=sign_p(diff),block_p=sign_p(diff.reshape(5,2).mean(1))))
    adjust(contrasts).to_csv(out/'reversal.csv',index=False)
    adjust(rows).to_csv(out/'refresh.csv',index=False)


if __name__=='__main__':
    run(Path(sys.argv[1]))
