"""Exhaustive core cube and browser-side filtering of the full joint distribution."""
import sys
import gzip
import base64
import json
from pathlib import Path
import numpy as np
import pandas as pd
from conditional_contact import prepare, FACTORS, HORIZONS

CORE=['near','large','dense','persist3','book_heavy','high_vol','leader','intervening','near_same','near_opp']
METRICS=['hit','closer','reduction','approach']


def features(p):
    f=p[FACTORS].astype(float).copy()
    f['leader']=p.mass_rank.eq(1)
    f['intervening']=p.inner_count.gt(0)
    f['near_same']=p.near_same.gt(0)
    f['near_opp']=p.near_opp.gt(0)
    f['local_leader']=np.where(p.near & (p.near_same+p.near_opp>0),p.near_rank.eq(1),np.nan)
    f['larger_intervening']=p.inner_max>p.focal_mass
    f['opp_closer']=p.opp_closer>0
    for key in ['nearest','largest','market']:
        rival=p['rival_'+key]
        f[key+'_same']=np.where(rival!=0,rival==1,np.nan)
    for key in ['distance','size','density']:
        f[key+'_Q']=p['q_'+key]
    f['volume_rank']=p.mass_rank.clip(upper=3)
    f['near_rivals']=(p.near_same+p.near_opp).clip(upper=3)
    return f.astype(float).fillna(255).astype('uint8')


def cube(f,values,days,assets):
    # 255 means unknown. Include these rows only in the unrestricted margin.
    indices=[np.minimum(f[k].to_numpy(),2) for k in CORE]
    shape=tuple(int(i.max())+1 for i in indices)
    loc=np.ravel_multi_index(indices,shape)
    size=np.prod(shape)
    def margins(a,op):
        for axis in range(len(shape)):
            total=op.reduce(a,axis=axis,keepdims=True)
            a=np.concatenate([total,a.take([0,1],axis=axis)],axis=axis)
        return a.reshape(3**len(shape),-1)
    bits=np.zeros(size,np.uint64)
    np.bitwise_or.at(bits,loc,np.left_shift(np.uint64(1),assets.astype('uint64')))
    coverage=margins(bits.reshape(shape),np.bitwise_or).ravel()
    count=np.bincount(loc,minlength=size)
    sums=[np.bincount(loc,weights=v,minlength=size) for v in values.T]
    delta=values[:,::2]-values[:,1::2]
    def daily(v):
        return np.bincount(loc*10+days,weights=v,minlength=size*10).reshape(size,10)
    mat=np.column_stack([count,*sums,daily(None),*[daily(v) for v in delta.T]])
    totals=margins(mat.reshape(*shape,-1),np.add)
    keep=totals[:,0]>0
    t=totals[keep]
    codes=np.array(np.unravel_index(np.flatnonzero(keep),(3,)*len(shape))).T
    r=pd.DataFrame(np.array(['*','0','1'])[codes],columns=CORE)
    r['order']=(codes>0).sum(1)
    r['pairs']=t[:,0].astype(int)
    r['assets']=[int(b).bit_count() for b in coverage[keep]]
    r['days']=(t[:,9:19]>0).sum(1)
    r['sparse']=(r.pairs<500)|(r.assets<10)|(r.days<10)
    signs=1.-2*((np.arange(512)[:,None]>>np.arange(10))&1)
    for j,k in enumerate(METRICS):
        r[k+'_zone']=t[:,1+2*j]/t[:,0]
        r[k+'_control']=t[:,2+2*j]/t[:,0]
        r[k+'_gap']=r[k+'_zone']-r[k+'_control']
        d=t[:,19+10*j:29+10*j]
        np.testing.assert_allclose(d.sum(1)/t[:,0],r[k+'_gap'],atol=1e-8)
        p=np.full(len(t),np.nan)
        eligible=np.flatnonzero(~r['sparse'])
        for start in range(0,len(eligible),1000):
            ix=eligible[start:start+1000]
            p[ix]=(abs(d[ix]@signs.T)>=abs(d[ix].sum(1))[:,None]-1e-8).mean(1)
        r[k+'_p']=p
    r['speed_gap']=r.approach_gap
    return r


def rankings(data,out):
    x=data.copy()
    labels=['far|near','smaller share|large share','low density|high density',
            'interrupted overlap|persistent','own depth no greater|own depth greater',
            'low volatility|high volatility','not largest|largest',
            'no intervening zone|intervening zone','no nearby same-side rival|nearby same-side rival',
            'no nearby opposite rival|nearby opposite rival']
    x['conditions']=[', '.join(label.split('|')[int(v)] for label,v in zip(labels,row) if v!='*')
                     for row in x[CORE].values]
    for key in ('hit','closer'):
        x[key+'_rank']=x.groupby('h')[key+'_zone'].rank(ascending=False,method='min').astype(int)
    x=x.sort_values(['h','hit_rank','closer_rank'])
    x['frontier']=x.groupby('h').closer_rank.transform(lambda a:a<a.cummin().shift(fill_value=len(x)+1))
    x.to_csv(out/'probability_rankings.csv',index=False,float_format='%.8g')
    lines=['# Contact and convergence probability rankings','',
           'The 129 configurations had positive gaps on all four measures at all five horizons. Each panel ranks observed probabilities within this exploratory sample. The frontier lists distinct probability pairs where no other configuration improves either rate without lowering the other. Overlapping filters can select the same observations.',
           '', 'Contact means a touch at any time within the horizon. Convergence means the midpoint ends closer to the original interval. Controls use matched intervals. Rates are percentages. Only listed filters apply. [Definitions](COMBINATIONS.md) and [all ranks](probability_rankings.csv).',
           '', 'Largest refers to assigned volume across the book. Share is relative to same-side volume. Interrupted overlap means at least one of the previous three minutes lacked same-side overlap.']
    for h in (15,1,5,30,60):
        g=x[x.h==h]
        for title,t in [('Highest contact',g.head(5)),('Highest convergence',g.nsmallest(5,'closer_rank')),('Joint frontier',g[g.frontier])]:
            lines.extend(['',f'## {title} at {h} minutes','','| Conditions | Pairs | Assets | Contact | Control | Convergence | Control |','|---|---:|---:|---:|---:|---:|---:|'])
            for r in t.itertuples():
                lines.append(f'| {r.conditions} | {r.pairs:,} | {r.assets} | {r.hit_zone:.2f} | {r.hit_control:.2f} | {r.closer_zone:.2f} | {r.closer_control:.2f} |')
    (out/'PROBABILITY_RANKINGS.md').write_text(chr(10).join(lines)+chr(10),encoding='utf8')


def consistency(data,out):
    g=data[~data['sparse']].groupby(CORE)
    minima=g[['pairs','assets',*[k+'_gap' for k in METRICS]]].min()
    full=minima[g.size()==len(HORIZONS)].copy()
    full['all_positive']=(full[[k+'_gap' for k in METRICS]]>0).all(axis=1)
    full['order']=(full.index.to_frame(index=False)!='*').sum(axis=1).to_numpy()
    chosen=full[full.all_positive].reset_index().copy()
    chosen['floor']=chosen[['hit_gap','closer_gap']].min(axis=1)
    positive=chosen.merge(data,on=CORE,suffixes=('_min',''))
    rankings(positive,out)
    positive.to_csv(
        out/'positive_configurations.csv',index=False,float_format='%.8g')
    full.sort_values(['all_positive','order','pairs'],ascending=[False,True,False]).to_csv(
        out/'combination_minima.csv',float_format='%.8g')


def run(p,out):
    f=features(p)
    days=pd.factorize(p.day,sort=True)[0]
    assets=pd.factorize(p.asset,sort=True)[0]
    blocks=[np.column_stack([days,assets,f]).astype('uint8').tobytes()]
    tables=[]
    ref=pd.read_csv(out/'convergence.csv').query("panel=='Overall'").set_index('h')
    for h in HORIZONS:
        v=[]
        for name,key in [('zone','real'),('ref','ctrl')]:
            mid=p[f'{name}_mid{h}']
            v.append([100.*p[key].between(1,h),100.*(mid>1e-8),mid,p[f'{name}_bp{h}']])
        values=np.column_stack([col for pair in zip(*v) for col in pair])
        ok=(p.follow>=h)&np.isfinite(values).all(1)&p[f'zone_close{h}'].notna()&p[f'ref_close{h}'].notna()
        values[~ok]=np.nan
        blocks.append(values.astype('<f4').tobytes())
        r=cube(f[ok],values[ok],days[ok],assets[ok])
        assert r.pairs.iloc[0]==ref.loc[h,'pairs']
        np.testing.assert_allclose(r.loc[0,['hit_gap','closer_gap','reduction_gap','approach_gap']].astype(float),
                                   ref.loc[h,['hit_gap','closer_gap','mid_gap','bp_gap']].astype(float))
        r['speed_gap']/=h
        tables.append(r.assign(h=h))
    data=pd.concat(tables,ignore_index=True)
    family=4*int((~data['sparse']).sum())
    for k in METRICS:
        data[k+'_adjusted']=(data[k+'_p']*family).clip(upper=1)
    data.to_csv(out/'combinations.csv.gz',index=False,float_format='%.8g',compression={'method':'gzip','mtime':0})
    consistency(data,out)
    print(len(data),family,flush=True)
    blob=base64.b64encode(gzip.compress(b''.join(blocks),compresslevel=3,mtime=0)).decode()
    template=Path(__file__).with_name('combinations.html').read_text(encoding='utf8')
    (out/'COMBINATIONS.html').write_text(template.replace('NROWS',str(len(p))).replace('FIELDS',json.dumps(list(f))).replace('PAYLOAD',blob),encoding='utf8')


if __name__=='__main__':
    folder=Path(sys.argv[1])
    run(prepare(pd.read_parquet(folder/'pairs.parquet')),folder)
