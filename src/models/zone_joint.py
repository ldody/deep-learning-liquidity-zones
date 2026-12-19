"""Exploratory H2 comparison of individual zones, net pressure and joint effects."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from zone_attraction import midpoint
from zone_intensity import BASE, fit
from structure_report import sign_p, adjust


def field(z):
    # Geometric mean of volume and volume per tick, discounted by center distance.
    center = z.distance_ticks + (z.width-1)/2
    w = z.mass / np.sqrt(z.width) / (1+center)
    def sides(v):
        return v.groupby([z.minute,z.side]).sum().unstack().reindex(columns=[-1,1])
    sums = sides(w)
    squares = sides(w*w)
    t = sums[-1]+sums[1]
    net = (sums[-1]-sums[1])/t
    # Twice the sum of unordered within-side pair products, ask less bid.
    pairs = (sums*sums-squares)
    reinforcement = (pairs[-1]-pairs[1])/t**2
    competition = 4*sums[-1]*sums[1]/t**2
    peak = w.groupby(z.minute).transform('max')
    leader = (-z.side*w.where(w==peak,0)).groupby(z.minute).sum()/t
    return pd.DataFrame(dict(net=net,leader=leader,reinforcement=reinforcement,
                             opposition=net*competition,competition=competition))


def build(m,z,asset):
    mid = midpoint(m,z,asset)
    x=m.set_index('minute').join(field(z))
    clock=x.index.hour*60+x.index.minute
    x=x.loc[x.valid & (x.spread>0) & (clock>=545) & (clock+15<1020),
            ['imbalance','spread','net','leader','reinforcement','opposition','competition']].copy()
    for h in [-5,1,5,15]:
        r=10000*np.log(mid.reindex(x.index+pd.Timedelta(minutes=h)).to_numpy()
                       /mid.reindex(x.index).to_numpy())
        x['prior' if h<0 else str(h)] = -r if h<0 else r
    return x.assign(day=x.index.normalize(),asset=asset.ISIN).dropna()


def run(root):
    data=[]
    for a in pd.read_csv('data/assets.csv').itertuples():
        folder=root/a.ISIN
        data.append(build(pd.read_parquet(folder/'minutes.parquet'),
                          pd.read_parquet(folder/'zones.parquet'),a))
    x=pd.concat(data,ignore_index=True)
    days=sorted(x.day.unique())
    assert len(days)==22 and x.asset.nunique()==39
    rows=[]
    for day in days[12:]:
        train=x[x.day<day]
        test=x[x.day==day]
        for h in ['1','5','15']:
            y=test[h]
            errors=[]
            for terms in [[],['leader'],['net'],['net','reinforcement','opposition']]:
                cols=BASE+terms
                beta,offset=fit(train,cols,h)
                residual=y-(test[cols]@beta+test.asset.map(offset))
                assert residual.notna().all()
                errors.append((residual**2).mean())
            reverse=(test.leader*test.net<0)
            rows.append(dict(day=day,h=int(h),n=len(y),reversed_n=reverse.sum(),
                strongest=(np.sign(test.leader)*y).mean(),net=(np.sign(test.net)*y).mean(),
                reversed_net=(np.sign(test.net[reverse])*y[reverse]).mean(),
                strongest_skill=100*(1-errors[1]/errors[0]),net_skill=100*(1-errors[2]/errors[0]),
                joint_skill=100*(1-errors[3]/errors[0]),extra_skill=100*(1-errors[3]/errors[2])))
    out=root/'reach'
    out.mkdir(exist_ok=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/'joint_days.csv',index=False)
    results=[]
    for h,g in df.groupby('h'):
        for col in df.columns[4:]:
            b=g[col].to_numpy()
            assert len(b)==10 and np.isfinite(b).all()
            results.append(dict(h=h,metric=col,mean=b.mean(),positive_days=(b>0).sum(),
                                p=sign_p(b),block_p=sign_p(b.reshape(5,2).mean(1))))
    adjust(results).to_csv(out/'joint.csv',index=False)


if __name__=='__main__':
    run(Path(sys.argv[1]))
