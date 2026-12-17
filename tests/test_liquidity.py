import sys
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/models"))
from liquidity import Liquidity, PROTOCOL
from cluster_walk_forward import daily_scores, rank


class LiquidityTests(unittest.TestCase):
    def setUp(self):
        self.levels = pd.DataFrame(dict(side=[1]*5+[-1]*5,
            price=[0, 1, 2, 3, 20, 30, 31, 32, 33, 50],
            size=[10, 50, 10, 25, 5]*2))
        self.labels = np.array([0, 1, 0, 2, -1, 3, 4, 3, 5, -1])

    def test_nested_and_adjacent(self):
        book = Liquidity(self.levels, 1, None, PROTOCOL)
        result = book.score(self.labels, True)
        self.assertEqual(result["overlap_pairs"], 2)
        self.assertEqual(result["retained"], 4)
        self.assertAlmostEqual(result["elc"], .75-2/21)
        self.assertTrue(np.isnan(result["future_elc"]))
        self.assertEqual(len(json.loads(result["intervals"])), 4)
        self.assertEqual(book.score(self.labels, False)["elc"], 0)
        self.assertEqual(book.score(np.repeat([0, 1], 5), True)["retained"], 0)
        labels = np.arange(10)
        self.assertEqual(book.score(labels, True)["retained"], 4)

    def test_future_only_affects_diagnostics(self):
        later = self.levels.replace({"side": {1:"Buy", -1:"Sell"}})
        book = Liquidity(self.levels, 1, later, PROTOCOL)
        result = book.score(self.labels, True)
        self.assertAlmostEqual(result["future_elc"], result["elc"])
        rows = []
        for name, quality in [("a", .3), ("b", .1)]:
            rows.append(dict(result, minute="2023-10-02", setting=name, elc=quality,
                enclosed=quality+.1, span=.1, future_elc=1-quality, volume_coverage=1.,
                sides_scored=2, mixed_side_zones=0, zones=6, noise_fraction=0.,
                within_side_silhouette=1-quality, fit_status="ok"))
        daily = daily_scores(pd.DataFrame(rows)).assign(asset="x")
        self.assertEqual(rank(daily, daily).iloc[0].setting, "a")

    def test_uncapped_and_multiple_horizons(self):
        frame = pd.DataFrame(dict(side=[1]*7+[-1]*7,
            price=list(range(0, 28, 4))+list(range(40, 68, 4)), size=1))
        later = frame.replace({"side": {1:"Buy", -1:"Sell"}})
        result = Liquidity(frame, 1, {1:later, 15:later}, PROTOCOL).score(np.arange(14), True)
        self.assertEqual(result["retained"], 14)
        self.assertEqual(result["top10_count"], 10)
        self.assertGreater(result["elc"], result["top10_elc"])
        self.assertAlmostEqual(result["level_elc"], result["elc"])
        self.assertAlmostEqual(result["future_elc_1m"], result["level_future_elc_15m"])
        self.assertEqual(result["future_available"], 0)
        self.assertAlmostEqual(result["sensitivity_width5"], result["elc"])
