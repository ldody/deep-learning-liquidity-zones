"""Replay zone selection on pilot memberships. Future volumes are evaluation-only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from walk_forward import folds
from zone_audit import measure


def bands(price, side, volume, future):
    result = {}
    for sign in (-1, 1):
        idx = side == sign
        lo, hi = price[idx].min(), price[idx].max()
        n = hi-lo+1
        current = np.bincount(price[idx]-lo, weights=volume[idx], minlength=n)
        mask = (future.side == sign) & future.price.between(lo,hi)
        later = np.bincount(future.price[mask].to_numpy(int)-lo,
                            weights=future.volume[mask].to_numpy(float), minlength=n)
        result[sign] = (current, later)
    return result


def extract(zones, book, threshold, minimum=.01, cap=10):
    eligible = []
    for sign, (current, _) in book.items():
        group = [z for z in zones if z["side"]==sign]
        group.sort(key=lambda z: (-z["volume_per_tick"], -z["size"], z["lo"]))
        kept = []
        for z in group:
            density = z["volume_per_tick"]/current.mean()
            if density <= threshold or z["side_ratio"] < minimum:
                continue
            if all(z["hi"]+1 < k["lo"] or k["hi"]+1 < z["lo"] for k in kept):
                kept.append(z)
        eligible.extend(kept)
    selected = sorted(eligible, key=lambda z:(-z["size"], z["price_min"]))[:cap]
    vc = pc = future = 0.
    sides = 0
    for sign, (current, later) in book.items():
        mask = np.zeros(len(current), dtype=bool)
        for z in selected:
            if z["side"] == sign:
                mask[z["lo"]:z["hi"]+1] = True
        sides += int(mask.any())
        vc += .5 * current[mask].sum()/current.sum()
        pc += .5 * mask.mean()
        future += .5 * later[mask].sum()/later.sum() if later.sum() else np.nan
    widths = [z["ticks"] for z in selected]
    return dict(elc=vc-pc, volume=vc, span=pc, zones=len(selected), two_sides=int(sides==2),
                singletons=sum(w==1 for w in widths), future_elc=future-pc,
                future_volume=future), selected


def calculate(root, max_width=None):
    raw = pd.read_csv(root/"original.csv")
    labels = pd.read_csv(root/"memberships.csv")
    future = pd.read_csv(root/"future.csv").groupby("minute")
    metrics, exported = [], []
    for minute, frame in labels.groupby("minute"):
        price, side, vol = (frame[k].to_numpy() for k in ("price","side","volume"))
        later = future.get_group(minute) if minute in future.groups else pd.DataFrame(columns=["price","side","volume"])
        book = bands(price, side, vol, later)
        records = raw[raw.minute==minute].to_dict("records")
        records.append(dict(setting="price_levels",minute=minute,status="ok",mixed=0,original=np.nan))
        for rec in records:
            name = rec["setting"]
            assignment = np.arange(len(frame)) if name=="price_levels" else frame[name].to_numpy()
            audit, zones = measure(price,side,vol,assignment,1)
            valid = rec["status"]=="ok" and rec["mixed"]==0
            for threshold in (1.,1.5,2.):
                candidates = [z for z in zones if max_width is None or z["ticks"] <= max_width]
                scores, chosen = extract(candidates if valid else [],book,threshold)
                metrics.append(dict(**rec,**scores,threshold=threshold,
                    raw_overlap=int(audit["partial_pairs"]+audit["nested_pairs"]>0)))
                if threshold==1.5:
                    for z in chosen:
                        exported.append(dict(minute=minute,setting=name,side=z["side"],ticks=z["ticks"],
                            lower=z["price_min"]*frame.tick_size.iloc[0],upper=z["price_max"]*frame.tick_size.iloc[0],
                            assigned_size=z["size"],enclosed_volume=z["enclosed_volume"]))
    if max_width:
        root = root / f"width_{max_width}"
        root.mkdir(exist_ok=True)
    pd.DataFrame(exported).to_csv(root/"selected_zones.csv",index=False)
    data = pd.DataFrame(metrics)
    data.to_csv(root/"metrics.csv",index=False)
    return data


def evaluate(data, root):
    data = data.copy()
    data["day"] = pd.to_datetime(data.minute).dt.normalize()
    days = pd.DatetimeIndex(data.day.unique()).sort_values()
    results = []
    for threshold, block in data.groupby("threshold"):
        cand = block[block.setting!="price_levels"]
        means = cand.groupby(["day","setting"])[["elc","original"]].mean()
        for rolling in (False,True):
            for number, (h,v,t) in enumerate(folds(days,10,2,1,rolling),1):
                def avg(idx):
                    return means.loc[days[idx]].groupby("setting").mean()
                hist, val = avg(h), avg(v)
                mixed = cand[cand.day.isin(days[np.r_[h,v]])].groupby("setting").mixed.max()
                table = pd.DataFrame(dict(history=hist.elc,validation=val.elc,
                    balanced=(hist.elc+val.elc)/2,statistical=(hist.original+val.original)/2))
                def choose(key):
                    col = "original" if key=="statistical" else "elc"
                    valid = (mixed==0) & (hist[col]>0) & (val[col]>0)
                    return table.loc[valid].assign(tie=val[col]).sort_values(
                        [key,"tie","setting"],ascending=[False,False,True]).index[0]
                rules = {"ELC_validation":choose("validation"),"ELC_balanced":choose("balanced"),
                         "original_score":choose("statistical"),"fixed_legacy":"legacy",
                         "fixed_kmeans":"kmeans_k3","price_levels":"price_levels"}
                if number==1:
                    frozen = rules["ELC_balanced"]
                rules["ELC_static"]=frozen
                for rule, winner in rules.items():
                    test=block[(block.day==days[t[0]]) & (block.setting==winner)]
                    results.append(test.assign(fold=number,rule=rule,window="rolling" if rolling else "expanding",
                                               history_end=days[h[-1]],validation_end=days[v[-1]]))
    result = pd.concat(results,ignore_index=True)
    result.to_csv(root/"test_minutes.csv",index=False)
    cols=["elc","volume","span","zones","two_sides","singletons","future_elc","future_volume","raw_overlap"]
    daily=result.groupby(["threshold","window","rule","day","setting"])[cols].mean().reset_index()
    daily.to_csv(root/"test_daily.csv",index=False)
    summary=daily.groupby(["threshold","window","rule"])[cols].mean()
    summary.to_csv(root/"summary.csv")
    print(summary.loc[1.5,'expanding'].round(4).to_string())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    for width in (None, 5, 10):
        print("Max width",width)
        evaluate(calculate(args.root,width),args.root if width is None else args.root/f"width_{width}")
