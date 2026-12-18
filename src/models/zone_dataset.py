"""Build one reusable cache per asset from completed clustering runs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HALF = 128
WIDTH = 2 * HALF + 1
LOOKBACK = 150


def masks(rows, centers, tick, banded, isin=None):
    delta = np.zeros((len(rows), 2, WIDTH + 1), np.int32)
    records = [(i, *zone) for i, row in enumerate(rows) for zone in (json.loads(row) if isinstance(row,str) else row)]
    clipped = 0
    if records:
        i, side, lo, hi, _ = np.asarray(records).T
        i = i.astype(int)
        if not np.isin(side, [-1, 1]).all() or not (lo <= hi).all():
            raise ValueError("Invalid intervals")
        bounds = np.array([lo, hi])
        if banded:
            from tick_recovery import indices
            coords = indices(bounds, isin)
        else:
            coords = np.rint(bounds / tick)
        left, right = coords.astype(int) - centers[i] + HALF
        clipped = int(((left < 0) | (right >= WIDTH)).sum())
        channel = (side < 0).astype(int)
        np.add.at(delta, (i, channel, left.clip(0, WIDTH)), 1)
        np.add.at(delta, (i, channel, (right + 1).clip(0, WIDTH)), -1)
    return delta[:, :, :-1].cumsum(axis=-1) > 0, clipped, len(records)


def prepare(folder, setting, output, bar_label):
    cfg = json.loads((folder / "config.json").read_text())
    done = json.loads((folder / "complete.json").read_text())
    asset = cfg["source"].split("_")[0]
    info = pd.read_csv("data/assets.csv", index_col="ISIN").loc[asset]
    if setting not in cfg["grid"] or done["source"] != cfg["source"]:
        raise ValueError("Check clustering setting and completed book")
    cols = ["minute", "setting", "fit_status", "mixed_side_zones", "intervals"]
    chunks = pd.read_csv(folder / "snapshots.csv", usecols=cols, chunksize=20000)
    frame = pd.concat([c[c.setting == setting] for c in chunks])
    if len(frame) != done["minutes"] or frame.minute.duplicated().any():
        raise ValueError("Incomplete or duplicate snapshot rows")
    frame = frame[(frame.fit_status == "ok") & (frame.mixed_side_zones == 0)]
    write_cache(folder, setting, output, bar_label, cfg, asset, info, frame)


def prepare_guarded(folder, output, bar_label):
    from tick_recovery import GRIDS, version
    asset = folder.name
    info = pd.read_csv("data/assets.csv", index_col="ISIN").loc[asset]
    minutes = pd.read_parquet(folder/"minutes.parquet").set_index("minute").sort_index()
    zones = pd.read_parquet(folder/"zones.parquet")
    counts = zones.groupby("minute").size().reindex(minutes.index, fill_value=0)
    if (not minutes.index.is_unique or counts.sum()!=len(zones)
            or not counts.eq(minutes.zones).all() or minutes.index.normalize().nunique()!=22):
        raise ValueError(f"Inconsistent guarded export for {asset}")
    intervals = {t: [] for t in minutes.index[minutes.valid]}
    for t,side,lo,hi,mass in zones[["minute","side","lower","upper","mass"]].itertuples(index=False,name=None):
        intervals[t].append((side,lo,hi,mass))
    frame = pd.DataFrame(dict(minute=list(intervals), intervals=list(intervals.values())))
    protocol = {"mode":"guarded"}
    if asset in GRIDS:
        protocol["grid_version"] = version(asset)
    cfg = dict(start="2023-10-02", end="2023-10-31", protocol=protocol)
    write_cache(folder, "gmm_k10_diag_guarded", output, bar_label, cfg, asset, info, frame)


def write_cache(folder, setting, output, bar_label, cfg, asset, info, frame):
    times = pd.DatetimeIndex(frame.minute)
    bars = pd.read_csv(f"data/raw/OHLCV/{info.RIC}_OHLCV.csv", index_col="Local Time",
                       parse_dates=True).sort_index()
    bars = bars[["Open", "High", "Low", "Close", "Volume"]]
    calendar = bars.loc[cfg["start"]:cfg["end"]].index.normalize().unique()
    pos = bars.index.get_indexer(times + pd.Timedelta(minutes=int(bar_label == "end")))
    keep = pos >= LOOKBACK - 1
    bars["Close"] = bars.Close.ffill()
    for col in ["Open", "High", "Low"]:
        bars[col] = bars[col].fillna(bars.Close)
    bars["Volume"] = bars.Volume.fillna(0)
    view = np.lib.stride_tricks.sliding_window_view(bars.to_numpy(float), LOOKBACK, axis=0)
    x = view[pos[keep] - LOOKBACK + 1].transpose(0, 2, 1).copy()
    if not len(x) or not np.isfinite(x).all():
        raise ValueError(f"No usable windows or missing values for {asset}")
    close = x[:, -1, 3].copy()
    tick = float(info.Tick_step)
    banded = "grid_version" in cfg["protocol"]
    if banded:
        from tick_recovery import indices
        from tick_recovery import version
        if cfg["protocol"]["grid_version"] != version(asset):
            raise ValueError("Unexpected tick grid")
        center = indices(close, asset).astype(int)
    else:
        center = np.rint(close / tick).astype(int)
    x[:, :, :4] -= close[:, None, None]
    x[:, :, :4] /= info["1min"]
    v = x[:, :, 4]
    v -= v.min(axis=1, keepdims=True)
    v /= np.maximum(v.max(axis=1, keepdims=True), 1e-8)
    y, clipped, total = masks(frame.intervals[keep], center, tick, banded, asset)
    audit = dict(asset=asset, setting=setting, bar_label=bar_label, source=str(folder),
                 snapshots=len(times), matched=len(x), clipped=clipped, intervals=total,
                 radius=float(info["1min"]), banded=banded, tick=tick, protocol=cfg["protocol"])
    print(audit)
    output.mkdir(exist_ok=True, parents=True)
    np.savez(output / asset, x=x.astype("f"), y=np.packbits(y, axis=-1),
             t=times[keep].to_numpy("datetime64[ns]").astype("int64"), center=center,
             calendar=calendar.to_numpy("datetime64[ns]").astype("int64"), meta=json.dumps(audit))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("setting")
    p.add_argument("output", type=Path)
    p.add_argument("--bar-label", choices=["start", "end"], required=True)
    args = p.parse_args()
    if args.setting == "gmm_k10_diag_guarded":
        prepare_guarded(args.folder, args.output, args.bar_label)
    else:
        prepare(**vars(args))
