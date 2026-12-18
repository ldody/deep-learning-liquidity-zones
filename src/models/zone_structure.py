"""Replay price-interval nesting on saved memberships. No refitting or changes to input books."""
import argparse
import json
from pathlib import Path
from itertools import combinations
from typing import NamedTuple

import numpy as np
import pandas as pd

from cluster_comparison import load_book, ROOT
from cluster_full import GRID
from liquidity import Liquidity
from tick_recovery import transform

SETTINGS = sorted(GRID - {"legacy"})


class Zone(NamedTuple):
    lo: int
    hi: int
    mass: float
    count: int
    label: int

    @property
    def width(self):
        return self.hi-self.lo+1


def relations(zones):
    """Count every pair and assign each child to the narrowest containing parent once."""
    parents = {}
    nested = partial = adjacent = 0
    for left, right in combinations(sorted(zones, key=lambda z:(z.lo,-z.hi)), 2):
        if right.hi <= left.hi:
            nested += 1
            if right not in parents or (left.width,left.lo)<(parents[right].width,parents[right].lo):
                parents[right] = left
        elif right.lo <= left.hi:
            partial += 1
        elif right.lo == left.hi+1:
            adjacent += 1
    return parents, nested, partial, adjacent


def combine(zones, parents):
    groups = {}
    for z in zones:
        root = z
        while root in parents:
            root = parents[root]
        mass,n = groups.get(root,(0.,0))
        groups[root] = (mass+z.mass,n+z.count)
    return [z._replace(mass=m,count=n) for z,(m,n) in groups.items()]


def guarded(zones,total,length,rules):
    # Merge from the inside out. A rejected union leaves both children and parent available.
    parents=relations(zones)[0]
    live={z:z for z in zones}
    for parent in sorted(set(parents.values()),key=lambda z:z.width):
        children=[z for z in live if parents.get(z)==parent]
        proposed=parent._replace(mass=parent.mass+sum(live[z].mass for z in children),
                                 count=parent.count+sum(live[z].count for z in children))
        if select([proposed],total,length,rules)[0]:
            live[parent]=proposed
            for z in children:
                del live[z]
    return list(live.values())


def select(zones, total, length, rules):
    # Match Liquidity.score operation order exactly at floating-point cutoffs.
    qualified = [z for z in zones if z.width<=rules["max_ticks"] and
                 z.mass/total>=rules["min_share"] and
                 z.mass/z.width*length/total>rules["density"]]
    kept = []
    for z in sorted(qualified,key=lambda z:(-z.mass/z.width,-z.mass,z.lo)):
        if all(z.hi+1<k.lo or k.hi+1<z.lo for k in kept):
            kept.append(z)
    return qualified,kept


def overlap_share(sides):
    """Count nested children and both endpoints of partial intersections once per side."""
    affected=count=0
    for zones in sides:
        conflicts=set()
        for a,b in combinations(sorted(zones,key=lambda z:(z.lo,-z.hi)),2):
            if b.hi<=a.hi:
                conflicts.add(b)
            elif b.lo<=a.hi:
                conflicts.update((a,b))
        affected+=len(conflicts)
        count+=len(zones)
    return affected/count if count else 0.


def describe(sides, prefix):
    count = nested = partial = adjacent = children = pairs = 0
    nested_mass = mass = 0.
    for zones in sides:
        parent,n,p,a = relations(zones)
        count += len(zones)
        pairs += len(zones)*(len(zones)-1)//2
        nested += n
        partial += p
        adjacent += a
        children += len(parent)
        nested_mass += sum(z.mass for z in parent)
        mass += sum(z.mass for z in zones)
    data = dict(count=count, pairs=pairs, children=children, nested_pairs=nested,
                partial_pairs=partial, adjacent_pairs=adjacent, any_nested=int(nested>0),
                any_partial=int(partial>0), any_adjacent=int(adjacent>0),
                any_overlap=int(nested+partial>0), any_conflict=int(nested+partial+adjacent>0),
                child_share=children/count if count else np.nan,
                child_mass_share=nested_mass/mass if mass else np.nan)
    return {prefix+k:v for k,v in data.items()}


def measure(book, selected):
    # Resolve equal masses by actual price across sides.
    ordered = sorted([(i,z) for i,side in enumerate(selected) for z in side],
                     key=lambda t:(-t[1].mass,book.books[t[0]][2].min()+t[1].lo*book.tick))
    widths, gaps, densities, fill = [], [], [], []
    for zs,(_,_,_,_,vol,current,_) in zip(selected,book.books):
        last = None
        for z in sorted(zs):
            if last is not None:
                gaps.append(z.lo-last-1)
            last=z.hi
            widths.append(z.width)
            densities.append(z.mass/z.width*len(current)/vol.sum())
            fill.append(z.count/z.width)
    if gaps and min(gaps)<1:
        raise ValueError("Final separation violation")
    result=dict(zones=len(ordered), both_sides=int(all(selected)),above_ten=int(len(ordered)>10),
                mean_width=np.mean(widths) if widths else np.nan,
                singleton_share=np.mean(np.array(widths)==1) if widths else np.nan,
                mean_gap=np.mean(gaps) if gaps else np.nan,
                relative_density=np.mean(densities) if densities else np.nan,
                assigned_fill=np.mean(fill) if fill else np.nan)
    for prefix,subset in [("",ordered),("top10_",ordered[:10])]:
        coverage=span=0.
        future={h:0. for h in (1,5,15)}
        for i,(_,_,_,_,vol,current,later) in enumerate(book.books):
            chosen=[slice(z.lo,z.hi+1) for j,z in subset if j==i]
            coverage+=sum(current[k].sum() for k in chosen)/2
            span+=sum(k.stop-k.start for k in chosen)/len(current)/2
            for h in future:
                future[h]+=sum(later[h][k].sum() for k in chosen)/2 if h in later else np.nan
        result.update({prefix+"quality":coverage-span,prefix+"coverage":coverage,prefix+"span":span})
        for h,value in future.items():
            result[prefix+f"volume_{h}m"]=value
            result[prefix+f"elc_{h}m"]=value-span
        if len(ordered)<=10:
            result.update({"top10_"+k:v for k,v in result.items() if k in ("quality","span","coverage")
                           or k.startswith(("elc_","volume_"))})
            break
    return result


def replay(book, labels, valid=True):
    raw, merged = [], []
    for sign,mask,prices,x,vol,current,later in book.books:
        side = []
        part=labels[mask]
        if valid:
            for label in np.unique(part[part>=0]):
                idx=part==label
                ticks=x[idx]
                side.append(Zone(int(ticks.min()),int(ticks.max()),float(vol[idx].sum()),len(ticks),label))
        raw.append(side)
        merged.append(combine(side,relations(side)[0]))
    stats=describe(raw,"raw_")
    safe=[guarded(zs,b[4].sum(),len(b[5]),book.rules) for zs,b in zip(raw,book.books)]
    for mode,groups in [("filter",raw),("merge",merged),("guarded",safe)]:
        eligible,chosen=zip(*(select(zs,b[4].sum(),len(b[5]),book.rules)
                              for zs,b in zip(groups,book.books)))
        details={**stats,**describe(groups,"candidate_"),**describe(eligible,"eligible_")}
        if not valid:
            details={k:np.nan for k in details}
        scores=measure(book,chosen)
        share=overlap_share(eligible)
        scores["eligible_affected_share"]=share if valid and any(eligible) else np.nan
        scores["eval_cluster"]=scores["quality"]*(1-share)
        scores["eval_snapshot"]=0. if share else scores["quality"]
        # Freeze detection and use the same minutes for the entire persistence curve.
        common=all(np.isfinite(scores[f"elc_{h}m"]) for h in (1,5,15))
        scores["common_available"]=int(common)
        for key in ("quality","elc_1m","elc_5m","elc_15m"):
            scores["common_"+key]=scores[key] if common else np.nan
        for stage in ("raw","eligible"):
            scores["common_"+stage]=details[stage+"_any_overlap"] if common else np.nan
        scores["strict_elc"]=0 if details["eligible_any_conflict"] else scores["quality"]
        scores["removed_mass_share"]=(sum(z.mass for side in eligible for z in side)-
            sum(z.mass for side in chosen for z in side))/sum(b[4].sum() for b in book.books)
        yield dict(mode=mode,valid=int(valid),**details,**scores)


def worker(folder,out):
    cfg=json.loads((folder/"config.json").read_text())
    info=json.loads((folder/"complete.json").read_text())
    protocol=cfg["protocol"]
    path=ROOT/"data/processed/FOB/LOB"/cfg["source"]
    if path.stat().st_size!=cfg["size"] or path.stat().st_mtime_ns!=cfg["mtime"]:
        raise ValueError("Book changed since fitting")
    asset,keys,latest,groups=load_book(path,cfg["start"],cfg["end"],cfg["limit"],cfg["per_day"],
                                      protocol["horizons"],cfg["stride"])
    banded="grid_version" in protocol
    if banded:
        from tick_recovery import version
        if protocol["grid_version"] != version(asset.name):
            raise ValueError("Unexpected tick grid")
    out.mkdir(parents=True,exist_ok=True)
    parts=[]
    for first in range(0,len(keys),100):
        src=folder/"chunks"/f"{first:06d}.parquet"
        target=out/("adjusted_"+src.name)
        parts.append(target)
        if target.exists():
            continue
        frame=pd.read_parquet(src)
        records=[]
        if len(frame):
            old=pd.read_csv(src.with_suffix(".csv"),parse_dates=["minute"],
                usecols=["minute","setting","fit_status","mixed_side_zones","elc","raw_overlap","future_elc"])
            lookup={(r.minute,r.setting):r for r in old.itertuples()}
            for minute,levels in frame.groupby("minute"):
                later={h:groups.get_group(latest.loc[minute+pd.Timedelta(minutes=h)])
                       for h in protocol["horizons"] if minute+pd.Timedelta(minutes=h) in latest.index}
                if banded:
                    _,later,_=transform(groups.get_group(latest.loc[minute]),later,asset)
                    levels=levels.assign(price=levels.tick_index)
                tick=1. if banded else asset["Tick_step"]
                book=Liquidity(levels,tick,later,protocol)
                book.tick=tick
                for setting in SETTINGS+["price_levels"]:
                    baseline=setting=="price_levels"
                    ref=None if baseline else lookup[minute,setting]
                    valid=baseline or (ref.fit_status=="ok" and not ref.mixed_side_zones)
                    labels=np.arange(len(levels)) if baseline else levels[setting].to_numpy()
                    for row in replay(book,labels,valid):
                        if not baseline and row["mode"]=="filter":
                            if not np.allclose([row["quality"],row["elc_5m"]],
                                               [ref.elc,ref.future_elc],atol=1e-8,rtol=0,equal_nan=True):
                                raise ValueError(
                                    f"Reproduction failed at {minute} {setting} in {src}: "
                                    f"saved (elc, +5m)=({ref.elc}, {ref.future_elc}), "
                                    f"replayed=({row['quality']}, {row['elc_5m']}), valid={valid}")
                            if valid and bool(row["raw_nested_pairs"]+row["raw_partial_pairs"])!=bool(ref.raw_overlap):
                                raise ValueError("Raw overlap mismatch")
                        records.append(dict(day=minute.normalize(),setting=setting,
                                            mixed=0 if baseline else int(ref.mixed_side_zones>0),**row))
                        if baseline:
                            break
        tmp=target.with_suffix(".tmp")
        if records:
            group=pd.DataFrame(records).groupby(["day","setting","mode"])
            chunk=pd.concat([group.sum().add_prefix("sum_"),group.count().add_prefix("n_")],axis=1).reset_index()
            chunk.to_parquet(tmp,index=False)
        else:
            pd.DataFrame(columns=["day","setting","mode"]).to_parquet(tmp,index=False)
        tmp.replace(target)
        print(f"{path.name} {min(first+100,len(keys))}/{len(keys)}",flush=True)
    blocks=[pd.read_parquet(file) for file in parts]
    total=pd.concat([b for b in blocks if len(b)]).groupby(["day","setting","mode"]).sum()
    sums=total.filter(regex="^sum_").rename(columns=lambda k:k[4:])
    counts=total.filter(regex="^n_").rename(columns=lambda k:k[2:])
    daily=sums/counts.replace(0,np.nan)
    daily["minutes"]=counts.valid
    daily["mixed"]=sums.mixed
    for prefix in ("raw_","candidate_","eligible_"):
        for key in ("children","count","nested_pairs","partial_pairs","adjacent_pairs","pairs"):
            daily[prefix+key+"_total"]=sums[prefix+key]
    daily["valid_minutes"]=sums.valid
    if counts.valid.sum()!=info["minutes"]*(3*len(SETTINGS)+1):
        raise ValueError("Incomplete membership replay")
    daily["asset"]=path.name.split("_")[0]
    if not counts.eval_cluster.eq(counts.valid).all() or not np.isfinite(daily.eval_cluster).all():
        raise ValueError("Incomplete adjusted scores in replay checkpoints")
    target = out / "daily.csv"
    tmp = out / "daily.csv.tmp"
    daily.reset_index().to_csv(tmp,index=False)
    backup = out / "daily.before_adjustment.csv"
    if target.exists() and not backup.exists():
        from shutil import copyfile
        copyfile(target, backup)
    tmp.replace(target)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    worker(args.folder,args.out)
