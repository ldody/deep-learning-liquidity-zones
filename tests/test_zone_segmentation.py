import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/models"))
from zone_dataset import HALF, masks
from zone_segmentation import counts, intervals, metrics


class ZoneTests(unittest.TestCase):
    def test_union_and_empty(self):
        y, clipped, n = masks(["[[1,99,101,5],[1,100,100,2],[-1,101,101,3]]", "[]"],
                              np.array([100, 100]), 1., False)
        self.assertEqual((clipped, n), (0, 3))
        self.assertEqual(y.sum(), 4)
        self.assertEqual(counts(y).tolist(), [2, 0])
        self.assertEqual(metrics(y, y)["f1"], 1)
        self.assertEqual(metrics(y, ~y)["f1"], 0)

    def test_recovered_boundary(self):
        y, _, _ = masks(["[[-1,19.995,20.01,1]]"], np.array([0]), .01, True)
        self.assertTrue(y[0, 1, HALF-1:HALF+2].all())
        zones = intervals(y, np.array(["x"]), pd.date_range("2023-10-02", periods=1).asi8,
                          np.array([0]), [dict(asset="x", banded=True)])
        self.assertEqual(zones.side.tolist(), ["ask"])
        self.assertEqual(zones.lower.tolist(), [19.995])
        self.assertEqual(zones.upper.tolist(), [20.01])

    def test_outside_grid(self):
        y, clipped, _ = masks(["[[1,1,2,3],[1,328,350,2]]"], np.array([200]), 1, False)
        self.assertEqual(clipped, 2)
        self.assertEqual(y.sum(), 1)
        self.assertTrue(y[0, 0, -1])
