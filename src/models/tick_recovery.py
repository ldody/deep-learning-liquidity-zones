"""October 2023 sensitivity run. Assumed RTS 11 band, verified against incoming price grids."""
import json
import numpy as np
from liquidity import OffGridPrices

ASSETS = ("FR0010220475", "FR0014000MR3")
# Tick index zero at EUR 20, continuous across each price boundary.
BOUNDS = np.array([5., 10., 20., 50., 100.])
TICKS = np.array([.002, .005, .01, .02])
ORIGINS = np.array([-4500., -2000., 0., 3000.])


def indices(prices):
    p = np.asarray(prices, dtype=float)
    if not np.isfinite(p).all() or (p < 5).any() or (p >= 100).any():
        raise ValueError("Prices outside supported October recovery range [5,100)")
    j = np.searchsorted(BOUNDS, p, side="right")-1
    coords = ORIGINS[j]+(p-BOUNDS[j])/TICKS[j]
    bad = abs(coords-np.rint(coords)) > 1e-5
    if bad.any():
        raise OffGridPrices(f"Off-grid prices on banded grid, example={p[bad][0]}")
    return np.rint(coords)


def euros(coords):
    x = np.asarray(coords, dtype=float)
    j = np.searchsorted(ORIGINS,x,side="right")-1
    return np.round(BOUNDS[j]+(x-ORIGINS[j])*TICKS[j], 6)


def transform(snap, later, asset):
    # Apply the study's original euro radius before converting prices into tick coordinates.
    bid = snap.side.eq("Buy")
    lo = snap.price[bid].max()-asset["range"]
    hi = snap.price[~bid].min()+asset["range"]
    current = snap.loc[snap.price.between(lo,hi)].copy()
    current["price"] = indices(current.price)
    future = {}
    for horizon, frame in later.items():
        part = frame.loc[frame.price.between(lo,hi)].copy()
        try:
            part["price"] = indices(part.price)
        except OffGridPrices:
            continue  # unavailable horizon, never drop current data because of future prices
        future[horizon] = part
    return current, future, {"Tick_step":1., "range":np.inf}


def restore(scores, membership):
    membership["tick_index"] = membership["price"]
    membership["price"] = euros(membership["tick_index"])
    for row in scores:
        zones = json.loads(row["intervals"])
        for zone in zones:
            zone[1:3] = euros(zone[1:3]).tolist()
        row["intervals"] = json.dumps(zones,separators=(",",":"))
