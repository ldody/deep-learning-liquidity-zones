"""Economic evaluation of one partition on the original filtered book."""
import json

import numpy as np


PROTOCOL = dict(version="elc_v2", max_ticks=10, density=1.5, min_share=.01,
                max_zones=None, horizons=[1, 5, 15])


class OffGridPrices(ValueError):
    """A current book side cannot be measured with the configured tick."""


class Liquidity:
    def __init__(self, levels, tick, later, protocol):
        self.rules = protocol
        self.books = []
        for sign, name in ((1, "Buy"), (-1, "Sell")):
            mask = levels.side.to_numpy() == sign
            prices = levels.price.to_numpy()[mask]
            volume = levels["size"].to_numpy(float)[mask]
            if not len(prices) or volume.sum() <= 0:
                raise ValueError("Too few price levels")
            anchor = prices.min()
            offsets = (prices - anchor) / tick
            x = np.rint(offsets).astype(int)
            if not np.allclose(x, offsets, atol=1e-5, rtol=0):
                residual = np.abs(offsets - x)
                i = int(residual.argmax())
                raise OffGridPrices(
                    f"Off-grid prices side={name} Tick_step={tick:.12g} anchor={anchor:.12g} "
                    f"price={prices[i]:.12g} max_error_ticks={residual[i]:.8g} "
                    f"affected={int((residual > 1e-5).sum())}/{len(prices)}")
            current = np.bincount(x, weights=volume)
            futures = {}
            for h, frame in (later if isinstance(later, dict) else {5: later}).items():
                if frame is None:
                    continue
                rows = frame[(frame.side == name) & frame.price.between(anchor, prices.max())]
                y = np.rint((rows.price.to_numpy()-anchor)/tick).astype(int)
                weights = np.bincount(y, weights=rows["size"].to_numpy(float), minlength=len(current))
                if weights.sum() > 0:
                    futures[h] = weights / weights.sum()
            self.books.append((sign, mask, prices, x, volume, current/current.sum(), futures))
        self.benchmark = None

    def score(self, labels, valid, benchmark=False):
        rules = self.rules
        candidates = []
        overlaps = 0
        for sign, mask, prices, x, volume, current, _ in self.books:
            if not valid:
                break
            part = labels[mask]
            intervals = []
            total = volume.sum()
            for label in np.unique(part[part >= 0]):
                member = part == label
                a, b = x[member].min(), x[member].max()
                if not benchmark:
                    overlaps += sum(a <= right and left <= b for left, right in intervals)
                    intervals.append((a, b))
                width = int(b-a+1)
                mass = float(volume[member].sum())
                bounds = prices[member]
                candidates.append((-mass/width, -mass, float(bounds.min()), float(bounds.max()),
                                   sign, a, b, width, mass/total, mass/width*len(current)/total,
                                   current[a:b+1].sum()/2, width/len(current)/2))
        candidates.sort()

        def select(width, density, minimum):
            kept = []
            for z in candidates:
                if z[7] > width or z[8] < minimum or z[9] <= density:
                    continue
                if all(k[4] != z[4] or z[6]+1 < k[5] or k[6]+1 < z[5] for k in kept):
                    kept.append(z)
            return sorted(kept, key=lambda z: (z[1], z[2]))

        def quality(zones):
            return sum(z[10]-z[11] for z in zones)

        w, d, m = rules["max_ticks"], rules["density"], rules["min_share"]
        chosen = select(w, d, m)
        if not benchmark and self.benchmark is None:
            self.benchmark = self.score(np.arange(len(labels)), True, True)
        coverage = sum(z[10] for z in chosen)
        span = sum(z[11] for z in chosen)
        extras = dict(top10_elc=quality(chosen[:10]),
                      top10_count=min(10, len(chosen)), raw_overlap=float(overlaps>0) if valid else np.nan)
        for key, settings in {"width5": (5,d,m), "width20": (20,d,m),
                              "density1": (w,1,m), "density2": (w,2,m),
                              "share005": (w,d,.005), "share02": (w,d,.02)}.items():
            extras["sensitivity_"+key] = quality(select(*settings))
        for h in rules["horizons"]:
            value = 0.
            for sign, _, _, _, _, _, futures in self.books:
                if h not in futures:
                    value = np.nan
                    break
                value += sum(futures[h][z[5]:z[6]+1].sum() for z in chosen if z[4]==sign)/2
            suffix = "" if h==5 else f"_{h}m"
            extras["future_volume"+suffix] = value
            extras["future_available"+suffix] = int(np.isfinite(value))
            extras["future_elc"+suffix] = value-span
        if benchmark:
            return dict(level_elc=quality(chosen), level_count=len(chosen),
                        level_coverage=coverage, level_span=span,
                        **{"level_"+k:v for k,v in extras.items() if k.startswith("future_elc")})
        extras.update(self.benchmark)
        exported = [[z[4], z[2], z[3], -z[1]] for z in chosen]
        return dict(elc=coverage-span, enclosed=coverage, span=span, retained=len(chosen),
                    two_sides=int(len({z[4] for z in chosen})==2),
                    overlap_pairs=overlaps if valid else np.nan,
                    intervals=json.dumps(exported, separators=(",", ":")), **extras)
