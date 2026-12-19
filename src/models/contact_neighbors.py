"""Rivals are all other guarded intervals in the focal security-minute."""
import numpy as np


def neighbors(z, near_limit):
    side = z.side.to_numpy()
    dist = z.distance_ticks.to_numpy()
    width = z.width.to_numpy()
    mass = z.mass.to_numpy()
    n = len(z)
    groups = z.groupby('minute',sort=False)
    count = groups.minute.transform('size').to_numpy()
    rank = groups.cumcount().to_numpy()
    ordered = np.argsort(z.minute.to_numpy(),kind='stable')
    a = np.repeat(np.arange(n),count)
    b = ordered[(np.argsort(ordered)[a]-rank[a]) +
                np.arange(len(a))-np.repeat(count.cumsum()-count,count)]
    keep = a!=b
    a,b = a[keep],b[keep]
    same = side[a]==side[b]
    closer = dist[b]<dist[a]
    near = dist[b]<=near_limit
    def total(mask):
        return np.bincount(a[mask],minlength=n)
    def biggest(mask, value=mass):
        result = np.zeros(n)
        np.maximum.at(result,a[mask],value[b[mask]])
        return result
    def rival(key):
        # Ties: larger mass, then closer to mid, then original export order.
        order=np.lexsort((b,dist[b],-mass[b],key,a))
        first=order[np.r_[True,np.diff(a[order])!=0]] if len(order) else order
        r=np.zeros(n,dtype=np.int8)
        r[a[first]]=np.where(same[first],1,-1)
        return r
    gap=np.where(same,abs((dist[a]+(width[a]-1)/2)-(dist[b]+(width[b]-1)/2))
                 -(width[a]+width[b]-2)/2,dist[a]+dist[b])
    all_other=np.ones(len(a),bool)
    return dict(rival_nearest=rival(gap),rival_largest=rival(-mass[b]),
                rival_market=rival(dist[b]),
                near_same=total(near&same),near_opp=total(near&~same),
                near_max=biggest(near),near_side_max=biggest(near&same),
                max_other=biggest(all_other),
                focal_mass=mass,inner_count=total(closer&same),
                inner_max=biggest(closer&same),opp_closer=total(closer&~same),
                mass_rank=1+total(mass[b]>mass[a]),near_rank=1+total(near&(mass[b]>mass[a])))
