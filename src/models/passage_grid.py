"""All nonempty first-passage combinations with explicit conditional denominators."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from combinations import CORE,features
from conditional_contact import prepare,HORIZONS


def aggregate(p,h):
    f=p[['filter_'+k for k in CORE]].rename(columns=lambda c:c[7:]) if 'filter_near' in p else features(p)
    codes=[np.minimum(f[k].to_numpy(),2) for k in CORE]
    shape=tuple(max(2,int(i.max())+1) for i in codes)
    loc=np.ravel_multi_index(codes,shape)
    def margin(v):
        a=np.bincount(loc,weights=v,minlength=np.prod(shape)).reshape(shape)
        for axis in range(len(shape)):
            a=np.concatenate([a.sum(axis=axis,keepdims=True),a.take([0,1],axis=axis)],axis=axis)
        return a.ravel()
    n=margin(None)
    mask=n>0
    keys=np.array(np.unravel_index(np.flatnonzero(mask),(3,)*len(shape))).T
    r=pd.DataFrame(np.array(['*','0','1'])[keys],columns=CORE)
    r['h']=h
    r['pairs']=n[mask].astype(int)
    def count(v):
        return margin(v)[mask].astype(int)
    def mean(v,sel,den):
        return count_float(np.where(sel,v,0))/np.where(den>0,den,np.nan)
    def count_float(v):
        return margin(v)[mask]
    for key in ['asset','day']:
        r[key+'s']=sum(count(p[key].eq(a))>0 for a in p[key].unique())
    hit=[p[k+'_time'].between(1,h).to_numpy() for k in ('zone','ref')]
    both=hit[0]&hit[1]
    multi=both&(p.zone_time>1)&(p.ref_time>1)
    window=both.copy()
    for k in ('zone','ref'):
        window &= p[k+'_time'].between(4,h-3).to_numpy() & np.isfinite(p[k+'_pre']+p[k+'_post']).to_numpy()
    for name,m in [('paired',both),('multi',multi),('window',window)]:
        r[name]=count(m)
    for k,ok,old in zip(['zone','ref'],hit,['real','ctrl']):
        best=p[f'{k}_best{h}'].to_numpy()
        assert np.isfinite(best).all() and np.array_equal(best==100,ok)
        r[k+'_hits']=count(ok)
        r[k+'_best']=count_float(best)/r.pairs
        for level in (25,50,75,100):
            r[f'{k}_at{level}']=100*count(best>=level)/r.pairs
        r[k+'_cross_only']=100*count(ok&~p[old].between(1,h))/r.pairs
        for metric in ('time','points','ticks','bps','eff','sd'):
            v=p[k+'_'+metric].to_numpy()
            assert np.isfinite(v[ok]).all()
            for name,m,den in [('hits',ok,k+'_hits'),('paired',both,'paired'),('multi',multi,'multi')]:
                r[k+'_'+name+'_'+metric]=mean(v,m,r[den])
        for metric in ('pre','post'):
            r[k+'_'+metric]=mean(p[k+'_'+metric],window,r.window)
    return r


def save_inputs(p,out):
    columns=['follow','day','asset','real','ctrl']+[k+'_'+v for k in ['zone','ref'] for v in
        [*[f'best{h}' for h in HORIZONS],'time','points','ticks','bps','eff','sd','pre','post']]
    pd.concat([p[columns],features(p).add_prefix('filter_')],axis=1).to_parquet(out/'passage_inputs.parquet',index=False)


def query(out,filters):
    p=pd.read_parquet(out/'passage_inputs.parquet')
    for arg in filters:
        key,value=arg.split('=')
        p=p[p['filter_'+key]==int(value)]
    if p.empty:
        raise ValueError('No observations for this combination')
    rows=[]
    for h in HORIZONS:
        x=p[p.follow>=h]
        if len(x):
            rows.append(aggregate(x,h).iloc[0])
    if not rows:
        raise ValueError('No complete follow-up')
    table=pd.DataFrame(rows).drop(columns=CORE)
    table['conditions']=' '.join(filters)
    print(table.to_csv(index=False))


def run(p,out):
    save_inputs(p,out)
    frames=[]
    for h in HORIZONS:
        r=aggregate(p[p.follow>=h],h)
        print(h,len(r),flush=True)
        frames.append(r)
    all_rows=pd.concat(frames,ignore_index=True)
    all_rows.to_csv(out/'passage_combinations.csv.gz',index=False,float_format='%.7g',
                    compression={'method':'gzip','compresslevel':2,'mtime':0})
    all_rows[(all_rows[CORE]!='*').sum(axis=1)<=1].to_csv(out/'passage_summary.csv',index=False)


if __name__=='__main__':
    out=Path(sys.argv[1])
    if len(sys.argv)>2:
        query(out,sys.argv[2:])
    else:
        run(prepare(pd.read_parquet(out/'pairs.parquet')),out)
