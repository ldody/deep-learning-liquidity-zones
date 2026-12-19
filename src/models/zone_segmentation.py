"""Rolling, contemporaneous zone identification. One architecture and fold per worker."""
import time
START = time.monotonic()

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from walk_forward import folds
from zone_dataset import WIDTH, LOOKBACK, HALF

MODELS = ("frequency", "mlp", "cnn", "gru", "cnn_gru", "attention")


def load(cache, fold, expected):
    paths = sorted(cache.glob("*.npz"))
    if not paths or (expected and len(paths) != expected):
        raise ValueError(f"Found {len(paths)} caches, expected {expected}")
    days, metadata = [], []
    for path in paths:
        with np.load(path) as z:
            days.extend(z["calendar"])
            metadata.append(json.loads(str(z["meta"])))
    if len({(m["setting"], m["bar_label"]) for m in metadata}) != 1:
        raise ValueError("Inconsistent targets")
    calendar = np.unique(days)
    splits = list(folds(calendar, 10, 2, 1, rolling=True))
    if len(splits) != 10 or not 0 <= fold < 10:
        raise ValueError("Expected 22 sessions and zero-based fold 0..9")
    parts = [[], [], []]
    for path in paths:
        with np.load(path) as z:
            t, x, y, center = (z[k] for k in ("t", "x", "y", "center"))
            dates = pd.DatetimeIndex(t).normalize().asi8
            for part, ix in zip(parts, splits[fold]):
                mask = np.isin(dates, calendar[ix])
                part.append((x[mask], np.unpackbits(y[mask], axis=-1, count=WIDTH),
                             t[mask], center[mask], np.full(mask.sum(), path.stem)))
    data = [tuple(map(np.concatenate, zip(*part))) for part in parts]
    if any(not len(part[0]) for part in data):
        raise ValueError("Empty fold partition")
    return data, metadata


def network(tf, name, lr, **cfg):
    L = tf.keras.layers
    inputs = tf.keras.Input((cfg.get("lookback", LOOKBACK), cfg.get("channels",5)))
    x = inputs
    if name == "mlp":
        x = L.Dense(cfg.get("dense", 64), activation="relu")(L.Flatten()(x))
    else:
        if name == "gru":
            x = L.AveragePooling1D(4, padding="same")(x)
        else:
            x = L.Conv1D(cfg.get("filters",16), cfg.get("kernel",5), strides=2, activation="relu", padding="same")(x)
            x = L.MaxPooling1D(2, padding="same")(x)
        if name == "cnn":
            x = L.Conv1D(32, 3, activation="relu")(x)
            x = L.GlobalAveragePooling1D()(x)
        else:
            if cfg.get("layers",1)==2:
                x = L.GRU(cfg["units"], return_sequences=True)(x)
            x = L.GRU(cfg.get("units",24), return_sequences=name == "attention")(x)
            if name == "attention":
                weights = L.Softmax(axis=1)(L.Dense(1)(x))
                x = L.Flatten()(L.Dot(axes=1)([weights, x]))
    x = L.Dense(cfg.get("dense", 64), activation="relu")(x)
    x = L.Dropout(cfg.get("dropout",0.))(x)
    if cfg.get("decoder"):
        x = L.Reshape((WIDTH,4))(L.Dense(WIDTH*4)(x))
        x = L.Conv1D(8,5,padding="same",activation="relu")(x)
        x = L.Conv1D(2,3,padding="same",bias_initializer=tf.keras.initializers.Constant(-3.))(x)
        logits = L.Permute((2,1))(x)
    else:
        logits = L.Reshape((2, WIDTH))(L.Dense(2 * WIDTH, bias_initializer=tf.keras.initializers.Constant(-3.))(x))
    model = tf.keras.Model(inputs, logits)

    def loss(y, scores):
        y = tf.cast(y, scores.dtype)
        p = tf.sigmoid(scores)
        bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=scores)
        if cfg.get("focal"):
            bce *= tf.square(y-p)
        total = tf.reduce_sum(y + p, axis=(1, 2))
        hit = tf.reduce_sum(y * p, axis=(1, 2))
        return tf.reduce_mean(bce, axis=(1, 2)) + 1 - (2 * hit + 1) / (total + 1)

    optimizer = getattr(tf.keras.optimizers, cfg.get("optimizer","Adam"))
    model.compile(optimizer(learning_rate=lr), loss=loss)
    return model


def fit(args, name, train, valid, test, folder):
    if name == "frequency":
        freq = train[1].mean(axis=0)
        return [np.broadcast_to(freq, d[1].shape) for d in (valid, test)], dict(epochs=0)
    import tensorflow as tf
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    model = network(tf, name, args.lr)
    deadline = (time.monotonic() if args.model == "all" else START) + args.minutes * 60

    class Budget(tf.keras.callbacks.Callback):
        timed_out = False
        completed = 0
        best = np.inf

        def on_train_batch_end(self, batch, logs=None):
            if time.monotonic() >= deadline:
                self.timed_out = self.model.stop_training = True

        def on_epoch_end(self, epoch, logs=None):
            if self.timed_out:
                return
            if not np.isfinite(logs["val_loss"]):
                raise ValueError("Nonfinite validation loss")
            self.completed += 1
            if logs["val_loss"] < self.best:
                self.best = logs["val_loss"]
                self.best_epoch = epoch + 1
                self.model.save_weights(str(folder / "best.weights.h5"))
            if time.monotonic() >= deadline:
                self.timed_out = self.model.stop_training = True
            elif self.completed - self.best_epoch >= args.patience:
                self.model.stop_training = True

    budget = Budget()
    model.fit(*train[:2], validation_data=valid[:2], batch_size=args.batch,
              epochs=args.epochs, verbose=2, callbacks=[budget,
              tf.keras.callbacks.CSVLogger(str(folder / "history.csv"))])
    if not np.isfinite(budget.best):
        raise RuntimeError("No complete finite epoch within budget")
    model.load_weights(str(folder / "best.weights.h5"))
    probs = [tf.sigmoid(model.predict(d[0], batch_size=args.batch, verbose=0)).numpy()
             for d in (valid, test)]
    return probs, dict(epochs=budget.completed, best_epoch=budget.best_epoch,
                       budget_stop=budget.timed_out, val_loss=budget.best)


def counts(y):
    return y[:, :, 0].sum(axis=1, dtype=int) + (
        (y[:, :, 1:] > y[:, :, :-1]).sum(axis=(1, 2)))


def intervals(pred, assets, times, centers, meta):
    edges = np.diff(pred.astype(np.int8), axis=-1, prepend=np.int8(0), append=np.int8(0))
    row, side, left = np.where(edges == 1)
    right = np.where(edges == -1)[2] - 1
    bounds = np.array([left, right]) + centers[row] - HALF
    prices = np.empty(bounds.shape, dtype=float)
    for info in meta:
        mask = assets[row] == info["asset"]
        if info["banded"]:
            from tick_recovery import euros
            prices[:, mask] = euros(bounds[:, mask], info["asset"] if "protocol" in info else None)
        else:
            prices[:, mask] = bounds[:, mask] * info["tick"]
    return pd.DataFrame(dict(asset=assets[row], minute=pd.to_datetime(times[row], unit="ns"),
                             side=np.where(side, "ask", "bid"),
                             lower=prices[0].round(6), upper=prices[1].round(6)))


def metrics(y, pred):
    hit = int((y & pred).sum())
    actual, guessed = int(y.sum()), int(pred.sum())
    return dict(n=len(y), actual=actual, predicted=guessed, hits=hit,
                precision=hit / max(1, guessed), recall=hit / max(1, actual),
                f1=2 * hit / max(1, actual + guessed),
                iou=hit / max(1, actual + guessed - hit),
                count_mae=np.abs(counts(y) - counts(pred)).mean())


def run(args):
    (train, valid, test), meta = load(args.root / "cache", args.fold, args.assets)
    print("Train, validation, test", len(train[0]), len(valid[0]), len(test[0]))
    for name in MODELS if args.model == "all" else [args.model]:
        started = time.monotonic() if args.model == "all" else START
        folder = args.root / name / str(args.fold)
        folder.mkdir(parents=True, exist_ok=True)
        (pv, pt), stats = fit(args, name, train, valid, test, folder)
        y = valid[1]
        if not y.any():
            raise ValueError("Validation contains no positive ticks")

        def score(cut):
            mask = pv >= cut
            return 2 * (y & mask).sum() / (y.sum() + mask.sum())

        threshold = max([.005, .01, .02, .03, .05, .075, .1, .15, .2, .3, .4, .5, .6, .7, .8], key=score)
        pred = pt >= threshold
        _, truth, t, centers, assets = test
        result = dict(model=name, fold=args.fold, setting=meta[0]["setting"],
                      threshold=threshold, val_f1=score(threshold), **stats,
                      **metrics(truth, pred), seconds=time.monotonic() - started)
        print(result)
        rows = []
        for asset in np.unique(assets):
            mask = assets == asset
            rows.append(dict(asset=asset, **metrics(truth[mask], pred[mask])))
        pd.DataFrame(rows).to_csv(folder / "assets.csv", index=False)
        intervals(pred, assets, t, centers, meta).to_csv(folder / "zones.csv.gz", index=False)
        np.savez(folder / "predictions.npz", asset=assets, minute=t, center=centers,
                 pred=np.packbits(pred, axis=-1), truth=np.packbits(truth, axis=-1))
        (folder / "run.json").write_text(json.dumps(dict(args=vars(args), inputs=meta),
                                                    default=str, indent=2))
        pd.DataFrame([result]).to_csv(folder / "scores.csv", index=False)


def report(root, nfolds):
    rows = []
    for model in MODELS:
        for fold in range(nfolds):
            rows.append(pd.read_csv(root / model / str(fold) / "scores.csv"))
    scores = pd.concat(rows)
    scores.to_csv(root / "folds.csv", index=False)
    means = scores.groupby("model")[["f1", "iou", "precision", "recall", "count_mae", "seconds"]].mean()
    means["f1_sd"] = scores.groupby("model").f1.std()
    means.sort_values("f1", ascending=False).to_csv(root / "ranking.csv")
    print(means)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("model", choices=(*MODELS, "all", "report"))
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--assets", type=int, default=39)
    p.add_argument("--nfolds", type=int, default=10)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--minutes", type=float, default=47)
    args = p.parse_args()
    if args.model == "report":
        report(args.root, args.nfolds)
    else:
        run(args)
