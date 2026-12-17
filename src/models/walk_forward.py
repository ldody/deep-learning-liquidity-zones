"""Chronological evaluation of contemporaneous LOB bounds, independent of legacy caches."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def folds(times, train, valid, test, rolling=False):
    if min(train, valid, test) < 1:
        raise ValueError("Durations must be positive session counts")
    days = pd.DatetimeIndex(times).normalize()
    calendar = days.unique().sort_values()
    if len(calendar) < train + valid + test:
        raise ValueError("Insufficient sessions for one complete fold")
    for i in range(train, len(calendar) - valid - test + 1, test):
        cuts = (i - train if rolling else 0, i, i + valid, i + valid + test)
        yield tuple(np.flatnonzero(days.isin(calendar[a:b]))
                    for a, b in zip(cuts, cuts[1:]))


def samples(bars, labels, radius):
    """End each 100-row window at the label time. Keep the original zone ordering."""
    bars = bars.sort_index().between_time("09:00", "17:00").copy()
    if bars.index.has_duplicates or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Check timestamps and asset radius")
    bars["Volume"] = bars.Volume.fillna(0)
    bars["Close"] = bars.Close.ffill()
    values = bars[["Open", "High", "Low", "Close", "Volume"]].bfill(axis=1).to_numpy(float)
    groups = labels.sort_values("size", ascending=False, kind="stable").groupby("index")
    top = groups.head(10).sort_values("price_min", kind="stable")
    top = top.sort_values("index", kind="stable")
    times, counts = np.unique(top["index"].to_numpy(), return_counts=True)
    positions = bars.index.get_indexer(times)
    valid = positions >= 99
    if not valid.any():
        return
    windows = np.lib.stride_tricks.sliding_window_view(values, 100, axis=0).swapaxes(1, 2)
    x = windows[positions[valid] - 99]
    low = x[:, -1, 0] - radius
    width = 2 * radius
    x[:, :, :4] -= low[:, None, None]
    x[:, :, :4] /= width
    volume = x[:, :, 4]
    volume -= volume.min(axis=1, keepdims=True)
    span = volume.max(axis=1, keepdims=True)
    volume /= np.where(span == 0, 1, span)
    rows = np.repeat(np.arange(valid.sum()), counts[valid])
    slots = 10 - np.repeat(counts[valid].cumsum(), counts[valid]) + np.arange(len(rows))
    bounds = top[["price_min", "price_max"]].to_numpy(float)[np.repeat(valid, counts)]
    y = np.zeros((len(x), 10, 2))
    y[rows, slots] = (bounds - low[rows, None]) / width
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite OHLCV or zone bounds")
    for t, xx, yy, base, count in zip(bars.index[positions[valid]], x, y, low, counts[valid]):
        yield t, xx, yy, base, width, count


def load(args):
    assets = pd.read_csv(ROOT / "data/assets.csv").set_index("ISIN")
    rows, filters = [], {}
    for path in sorted((ROOT / "results/clustering/LOB").glob("*_clustering_LOB_1min.parquet.gzip")):
        isin = path.name.split("_")[0]
        if isin == "score" or (args.asset and isin not in args.asset):
            continue
        asset = assets.loc[isin]
        bars = pd.read_csv(ROOT / f"data/raw/OHLCV/{asset.RIC}_OHLCV.csv",
                           parse_dates=["Local Time"], index_col="Local Time")
        labels = pd.read_parquet(path)
        filters[isin] = "err" in labels
        if filters[isin]:
            labels = labels[labels.err.isin([0, 1])]
        elif not args.allow_missing_err:
            raise ValueError(f"{path.name} lacks err. Review before using --allow-missing-err")
        rows.extend((isin, t, x.astype("float32"), y.astype("float32"), low, width, count)
                    for t, x, y, low, width, count in samples(bars, labels, asset["1min"]))
    if not rows or set(args.asset or []) - {r[0] for r in rows}:
        raise ValueError("No matched samples for one or more requested assets")
    return list(zip(*rows)), filters


def run(args):
    (assets, times, inputs, targets, lows, widths, counts), filters = load(args)
    meta = pd.DataFrame(dict(asset=assets, time=times, low=lows, width=widths, count=counts))
    x, y = np.asarray(inputs, "float32"), np.asarray(targets, "float32")
    del inputs, targets
    plan = list(folds(times, args.train, args.valid, args.test, args.rolling))
    print(f"Available folds: {len(plan)}", flush=True)
    if args.fold is not None and not 1 <= args.fold <= len(plan):
        raise ValueError(f"Choose --fold between 1 and {len(plan)}")
    if args.array_id is not None and args.fold is None:
        raise ValueError("--array-id requires --fold")
    shared = args.array_id is not None
    name = f"slurm_{args.array_id}" if shared else datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT / "results/walk_forward" / name
    out.mkdir(parents=True, exist_ok=shared)
    print(out, flush=True)
    config = json.dumps(dict(vars(args), err_filtered=filters, available_folds=len(plan)), indent=2)
    if not shared:
        (out / "config.json").write_text(config)
    for number, parts in enumerate(plan, 1):
        if args.fold is not None and number != args.fold:
            continue
        folder = out / f"fold_{number:02}"
        folder.mkdir()
        if shared:
            (folder / "config.json").write_text(config)
        split = pd.concat([meta.iloc[idx].assign(split=name)
                           for name, idx in zip(("train", "validation", "test"), parts)])
        split.to_csv(folder / "split.csv", index=False)
        if args.plan_only or (args.smoke and args.fold is None and number > 1):
            continue
        import tensorflow as tf
        from regression_ANN import ANN_model
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(args.seed)
        train, valid, test = parts
        params = {}
        if args.smoke:
            train, valid, test = [idx[np.linspace(0, len(idx)-1, min(16, len(idx)), dtype=int)]
                                  for idx in parts]
            params = dict(num_units_CNN=4, num_units_GRU=4, num_units_output_bloc=8,
                          num_units_concat=8, dim_ff=8, num_heads=2)
        model = ANN_model().model_build(x.shape[1:], steps_per_execution=args.steps_per_execution, **params)
        weights = folder / "best.weights.h5"
        history = model.fit(x[train], {"bounds": y[train]},
                            validation_data=(x[valid], {"bounds": y[valid]}),
                            epochs=1 if args.smoke else args.epochs, batch_size=args.batch,
                            callbacks=[
                                tf.keras.callbacks.CSVLogger(str(folder / "training.csv")),
                                tf.keras.callbacks.ModelCheckpoint(str(weights), monitor="val_loss",
                                    save_best_only=True, save_weights_only=True),
                                tf.keras.callbacks.EarlyStopping(
                                    monitor="val_loss", patience=args.patience)],
                            verbose=2)
        losses = history.history["val_loss"]
        if not np.isfinite(losses).all():
            raise ValueError("Nonfinite validation loss")
        model.load_weights(str(weights))
        pred = model.predict(x[test], verbose=0)["bounds"]
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite predictions")
        report = meta.iloc[test].reset_index(drop=True)
        for name, array in [("estimated", pred), ("observed", y[test])]:
            for k in range(10):
                for j, bound in enumerate(("min", "max")):
                    value = report.low + report.width * array[:, k, j]
                    if name == "observed":
                        value = value.where(report["count"] >= 10-k)
                    report[f"{name}_{k}_{bound}"] = value
        report.to_csv(folder / "predictions.csv", index=False)
        mask = np.arange(10)[None, :] >= 10 - report["count"].to_numpy()[:, None]
        errors = np.abs(pred - y[test]) * report.width.to_numpy()[:, None, None]
        metrics = dict(n=len(test), zones=int(mask.sum()), bounds_mae_price=float(errors[mask].mean()),
                       epochs_run=len(losses), best_epoch=int(np.argmin(losses))+1,
                       best_val_loss=float(min(losses)))
        (folder / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in dict(train=10, valid=3, test=3, epochs=50, batch=32, seed=42).items():
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--asset", action="append")
    parser.add_argument("--fold", type=int, help="Run one fold, numbered from 1")
    parser.add_argument("--array-id", type=int, help="SLURM array job ID for grouping results")
    parser.add_argument("--steps-per-execution", type=int, default=1)
    parser.add_argument("--patience", type=int, default=5)
    for flag in ("rolling", "allow-missing-err", "plan-only", "smoke"):
        parser.add_argument("--" + flag, action="store_true")
    run(parser.parse_args())
