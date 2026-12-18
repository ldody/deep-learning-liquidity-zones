"""October 2023 empirical price grids. Reject inconsistent book prices."""
import json
import numpy as np
from liquidity import OffGridPrices

ASSETS = ("FR0010220475", "FR0014000MR3")
# Tick index zero at EUR 20, continuous across each price boundary.
BOUNDS = np.array([5., 10., 20., 50., 100.])
TICKS = np.array([.002, .005, .01, .02])
ORIGINS = np.array([-4500., -2000., 0., 3000.])


EXTRA = ("FR0000125007", "FR0000125486", "FR0010908533", "FR0011981968", "FR0000051807")
# Observed October OHLC increments. Only use the ranges around each traded book.
GRIDS = {isin: (BOUNDS, TICKS, ORIGINS) for isin in (*ASSETS, EXTRA[2], EXTRA[3])}
for isin, bounds, ticks in [
    (EXTRA[0], [20., 50., 100.], [.005, .01]),
    (EXTRA[1], [50., 100., 200.], [.01, .02]),
    (EXTRA[4], [50., 100., 200.], [.02, .05]),
]:
    GRIDS[isin] = (np.array(bounds), np.array(ticks), np.array([0., (bounds[1]-bounds[0])/ticks[0]]))


def version(isin):
    if isin not in GRIDS:
        raise ValueError(f"No October grid for {isin}")
    return "rts11_band5_v1" if isin in ASSETS else f"oct23_empirical_v1_{isin}"


def indices(prices, isin=None):
    bounds, ticks, origins = GRIDS[isin or ASSETS[0]]
    p = np.asarray(prices, dtype=float)
    if not np.isfinite(p).all() or (p < bounds[0]).any() or (p >= bounds[-1]).any():
        raise ValueError(f"Prices outside supported range for {isin}: {bounds}")
    j = np.searchsorted(bounds, p, side="right")-1
    coords = origins[j]+(p-bounds[j])/ticks[j]
    bad = abs(coords-np.rint(coords)) > 1e-5
    if bad.any():
        raise OffGridPrices(f"Off-grid prices on banded grid, example={p[bad][0]}")
    return np.rint(coords)


def euros(coords, isin=None):
    bounds, ticks, origins = GRIDS[isin or ASSETS[0]]
    x = np.asarray(coords, dtype=float)
    j = np.searchsorted(origins,x,side="right")-1
    return np.round(bounds[j]+(x-origins[j])*ticks[j], 6)


def transform(snap, later, asset):
    # Apply the study's original euro radius before converting prices into tick coordinates.
    bid = snap.side.eq("Buy")
    lo = snap.price[bid].max()-asset["range"]
    hi = snap.price[~bid].min()+asset["range"]
    current = snap.loc[snap.price.between(lo,hi)].copy()
    current["price"] = indices(current.price, asset.name)
    future = {}
    for horizon, frame in later.items():
        part = frame.loc[frame.price.between(lo,hi)].copy()
        try:
            part["price"] = indices(part.price, asset.name)
        except OffGridPrices:
            continue  # unavailable horizon, never drop current data because of future prices
        future[horizon] = part
    return current, future, {"Tick_step":1., "range":np.inf}


def restore(scores, membership, isin=None):
    membership["tick_index"] = membership["price"]
    membership["price"] = euros(membership["tick_index"], isin)
    for row in scores:
        zones = json.loads(row["intervals"])
        for zone in zones:
            zone[1:3] = euros(zone[1:3], isin).tolist()
        row["intervals"] = json.dumps(zones,separators=(",",":"))
