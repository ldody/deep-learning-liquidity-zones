"""Price-only ablations using the original fold cache and held-out days."""
import numpy as np

EXPERIMENTS=('asset_frequency','price_cnn','tick_cnn','tick_decoder','tick_focal')


def tick_inputs(d,meta):
    from tick_recovery import GRIDS,euros
    x,_,_,center,assets=d
    for m in meta:
        a=m['asset']
        rows=np.flatnonzero(assets==a)
        for start in range(0,len(rows),2048):
            i=rows[start:start+2048]
            delta=x[i,:,:4].astype(float)*m['radius']
            if m['banded']:
                bounds,ticks,origins=GRIDS[a]
                c=center[i,None,None]
                price=euros(c,a)+delta
                j=(np.searchsorted(bounds,price,side='right')-1).clip(0,len(ticks)-1)
                offset=origins[j]+(price-bounds[j])/ticks[j]-c
            else:
                offset=delta/m['tick']
            x[i,:,:4]=offset/128.
    if not np.isfinite(x[:,:,:4]).all():
        raise ValueError('Nonfinite input')


def asset_profile(train,d):
    profiles={a:train[1][train[4]==a].mean(axis=0) for a in np.unique(train[4])}
    out=np.empty(d[1].shape,np.float32)
    for a in np.unique(d[4]):
        if a not in profiles:
            raise ValueError(f'Missing training asset {a}')
        out[d[4]==a]=profiles[a]
    return out


def select_cut(y,p,cuts):
    # One histogram pass for all candidate cutoffs.
    if not y.any() or not np.isfinite(p).all():
        raise ValueError('Invalid validation data')
    bins=np.searchsorted(np.asarray(cuts,dtype=p.dtype),p.ravel(),side='right')
    def above(b):
        return np.bincount(b,minlength=len(cuts)+1)[::-1].cumsum()[::-1][1:]
    f=2*above(bins[y.ravel().astype(bool)])/(y.sum()+above(bins))
    i=int(f.argmax())
    return float(f[i]),cuts[i]


def interval_scores(y,p):
    # Sorted disjoint runs on the same side. Greedy earliest overlap
    # maximizes the number of one-to-one matches for interval lists.
    def runs(a):
        flat=a.reshape(-1,a.shape[-1])
        diff=np.diff(flat.astype(np.int8),axis=1,prepend=np.int8(0),append=np.int8(0))
        row,left=np.where(diff==1)
        return row,left,np.where(diff==-1)[1]
    ar,al,ah=runs(y)
    br,bl,bh=runs(p)
    i=j=hit=0
    while i<len(ar) and j<len(br):
        if ar[i]<br[j] or (ar[i]==br[j] and ah[i]<=bl[j]):
            i+=1
        elif br[j]<ar[i] or bh[j]<=al[i]:
            j+=1
        else:
            hit+=1
            i+=1
            j+=1
    return dict(interval_f1=2*hit/max(1,len(ar)+len(br)),
                interval_precision=hit/max(1,len(br)),interval_recall=hit/max(1,len(ar)))
