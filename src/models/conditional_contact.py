"""Post hoc conditional attraction on end-stamped matched intervals."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from structure_report import sign_p, adjust

HORIZONS=(1,5,15,30,60)
FACTORS=['near','large','dense','bid','book_heavy','zone_heavy','other_heavy',
         'crowded','high_elc','high_vol','high_turnover','wide',
         'persist1','persist3','persist5','persist10']
INTERACTIONS=[('near','large'),('near','dense'),('large','persist3'),
              ('dense','zone_heavy'),('high_elc','high_vol'),('near','crowded')]


def prepare(p):
    p=p.loc[p.lag.eq(1)&p.follow.ge(1)].copy().reset_index(drop=True)
    p['day']=p.minute.dt.normalize()
    p['dense']=p.q_density>2
    p['bid']=p.side==1
    p['book_heavy']=p.side*p.origin_imbalance>0
    p['zone_heavy']=p.zone_net>0
    p['other_heavy']=p.other_net>0
    p['cell']=p.near.astype(int)*4+p.large.astype(int)*2+p.dense.astype(int)
    assert p.asset.nunique()==39 and p.day.nunique()==10
    return p


def test(contrast, **keys):
    b=np.asarray(contrast,dtype=float)
    assert len(b)==10 and np.isfinite(b).all()
    return dict(**keys,delta_pp=b.mean(),positive_days=int((b>0).sum()),
                p=sign_p(b),block_p=sign_p(b.reshape(5,2).mean(1)))


def groups(x,fields):
    keys=['day',*fields]
    g=x.groupby(keys,observed=True)
    daily=g[['zone','control','gap']].mean()
    base=daily.groupby(level=fields).mean()
    base['days']=daily.groupby(level=fields).size()
    by=x.groupby(fields,observed=True)
    base['pairs']=by.size()
    base['assets']=by.asset.nunique()
    return daily,base.reset_index()


def contrasts(x,step,h):
    rows=[]
    parts=[]
    for key in FACTORS:
        daily=x.groupby(['day',key],observed=True).gap.mean().unstack()
        if daily.shape!=(10,2) or daily.isna().any().any():
            raise ValueError(f'Incomplete contrast {key} {step} {h}')
        rows.append(test(daily.iloc[:,1]-daily.iloc[:,0],step=step,h=h,factor=key))
        for flag in [0,1]:
            g=x[x[key]==flag]
            parts.append(dict(step=step,h=h,factor=key,flag=flag,pairs=len(g),assets=g.asset.nunique(),
                              **g.groupby('day')[['zone','control','gap']].mean().mean().to_dict()))
    for a,b in INTERACTIONS:
        g=x.groupby(['day',a,b],observed=True).gap.mean().unstack([a,b])
        g.columns=[(int(i),int(j)) for i,j in g.columns]
        v=g[1,1]-g[0,1]-g[1,0]+g[0,0]
        rows.append(test(v,step=step,h=h,factor=a+' x '+b))
    return rows,parts


def regress(x):
    # Same observations in all five nested specifications. Paired outcome in points.
    x=x.dropna(subset=['persist3','volatility']).copy()
    raw=pd.DataFrame(dict(distance=np.log1p(x.distance),width=np.log(x.width),
        bid=x.bid.astype(float),spread=x.spread_ticks,volatility=np.log(x.volatility),
        close_gap=x.close_gap,logvol=x.logvol,imbalance=x.imbalance,
        size=np.log(x.share),density=np.log(x.density),book=x.side*x.origin_imbalance,
        other=x.other_net,competition=np.log1p(x.competitors),concentration=x.elc,
        persistence=x.persist3))
    # Center and scale for descriptive estimates only.
    f=(raw-raw.mean())/raw.std()
    for a,b in [('distance','size'),('distance','density'),('size','persistence'),
                ('density','other'),('concentration','volatility'),('distance','competition')]:
        f[a+' x '+b]=f[a]*f[b]
    f['outcome']=x.gap
    f=f-f.groupby([x.day,x.asset]).transform('mean')
    rows=[]
    for date,g in f.groupby(x.day):
        y=g.outcome.to_numpy()
        # Density = share * band length / width. Separate size and density
        # specifications to avoid near-collinearity after demeaning.
        for k in [8,10,14,15,21]:
            for channel in (['base'] if k==8 else ['size','density']):
                exclude='density' if channel=='size' else 'size'
                cols=[c for c in g.columns[:k] if exclude not in c.split(' x ')]
                model={8:1,10:2,14:3,15:4,21:5}[k]
                X=g[cols]
                coef,_,rank,_=np.linalg.lstsq(X,y,rcond=None)
                if rank!=len(cols):
                    raise ValueError('Rank deficient')
                for term,v in zip(X.columns,coef):
                    rows.append(dict(day=date,model=model,channel=channel,term=term,beta=v,n=len(y)))
    daily=pd.DataFrame(rows)
    summary=[test(g.beta,model=model,channel=channel,term=term,n=g.n.sum())
             for (model,channel,term),g in daily.groupby(['model','channel','term'])]
    return daily,adjust(summary)


def plot(cells,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.7),layout='constrained')
    vmax=max(.01,abs(cells.gap).max())
    for ax,(label,g) in zip(axes,cells.groupby('panel',sort=False)):
        table=g.pivot(index='row',columns='col',values='gap')
        values=table.to_numpy()
        im=ax.imshow(values,cmap='BrBG',vmin=-vmax,vmax=vmax,aspect='auto')
        for (i,j),val in np.ndenumerate(values):
            ax.text(j,i,f'{val:+.2f}',ha='center',va='center',
                    color='white' if abs(val)>.55*vmax else '#15232d')
        ax.set_xticks(range(len(table.columns)),table.columns.astype(int))
        ax.set_yticks(range(len(table)),table.index.astype(int))
        ax.set_ylabel('Size quartile' if label=='Persistence' else 'Distance quartile')
        if label=='Persistence':
            ax.set_xticks([0,1],['No','Yes'])
            ax.set_xlabel('Prior 3 minutes')
        else:
            ax.set_xlabel(label+' quartile')
        ax.set_title(label,weight='bold')
    fig.colorbar(im,ax=axes,label='Zone minus control (pp)',shrink=.86)
    for ext in ('png','pdf'):
        fig.savefig(out/('conditional.'+ext),dpi=200)
    plt.close(fig)


def run(p,out):
    p=prepare(p)
    checks=[]
    cells=[]
    tests=[]
    levels=[]
    maps=[]
    audit=[]
    common=[]
    for step in (1,5,15):
        for h in HORIZONS:
            x=p[(p.minute.dt.minute%step==0)&(p.follow>=h)].copy()
            x['zone']=100.*x.real.between(1,h)
            x['control']=100.*x.ctrl.between(1,h)
            x['gap']=x.zone-x.control
            if step==1 and h==15 and x.asset.nunique()!=39:
                raise ValueError('Missing asset in main horizon')
            audit.append(x.groupby('asset').size().reindex(sorted(p.asset.unique()),fill_value=0).rename('pairs').reset_index().assign(step=step,h=h))
            by=x.groupby('day')[['zone','control','gap']].mean()
            checks.append(dict(step=step,h=h,pairs=len(x),assets=x.asset.nunique(),
                               days=len(by),**by.mean().to_dict()))
            complete=x[x.follow>=60]
            balanced=complete.groupby('day')[['zone','control','gap']].mean()
            common.append(dict(step=step,h=h,pairs=len(complete),assets=complete.asset.nunique(),
                               **balanced.mean().to_dict()))
            daily,base=groups(x,['cell'])
            cells.append(base.assign(step=step,h=h))
            rows,parts=contrasts(x,step,h)
            tests.extend(rows)
            levels.extend(parts)
            if step==1 and h==15:
                offsets = []
                for minute,g in x.groupby(x.minute.dt.minute%15):
                    offsets.append(dict(offset=minute,pairs=len(g),assets=g.asset.nunique(),
                        **g.groupby('day')[['zone','control','gap']].mean().mean().to_dict()))
                pd.DataFrame(offsets).to_csv(out/'conditional_offsets.csv',index=False)
                reg,models=regress(x)
                reg.to_csv(out/'conditional_reg_days.csv',index=False)
                models.to_csv(out/'conditional_models.csv',index=False)
                for label,a,b in [('Size','q_distance','q_size'),('Density','q_distance','q_density'),
                                  ('Persistence','q_size','persist3')]:
                    _,grid=groups(x,[a,b])
                    maps.append(grid.rename(columns={a:'row',b:'col'}).assign(panel=label))
    grid=pd.concat(maps)
    grid.to_csv(out/'conditional_grid.csv',index=False)
    plot(grid,out)
    pd.concat(audit).to_csv(out/'conditional_coverage.csv',index=False)
    pd.DataFrame(common).to_csv(out/'conditional_common.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'conditional_summary.csv',index=False)
    pd.concat(cells).to_csv(out/'conditional_cells.csv',index=False)
    pd.DataFrame(levels).to_csv(out/'conditional_levels.csv',index=False)
    adjust(tests).to_csv(out/'conditional_contrasts.csv',index=False)


if __name__=='__main__':
    path=Path(sys.argv[1])
    run(pd.read_parquet(path/'pairs.parquet'),path)
