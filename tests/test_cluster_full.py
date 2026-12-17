import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/models"))
import cluster_comparison as comparison
from cluster_full import BASE, GRID, side_partitions
from cluster_walk_forward import daily_scores


class FullGridTests(unittest.TestCase):
    def test_reuse_matches_fresh_and_skips_twelve_fits(self):
        data = pd.DataFrame(dict(index=0, price=np.arange(25.), size=np.arange(1, 26),
                                 side=["Buy"] * 11 + ["Sell"] * 14))
        prep = comparison.ClusteringPreprocess.__new__(comparison.ClusteringPreprocess)
        asset = {"Tick_step": 1., "range": 50.}
        with threadpool_limits(1):
            fresh = list(comparison.compare(data, asset, prep, extra=side_partitions))
            cached = [r for r in fresh if r["setting"] in BASE]
            legacy = next(comparison.candidates(1.))
            with patch.object(comparison, "candidates", return_value=[legacy]):
                resumed = list(comparison.compare(data, asset, prep, extra=side_partitions, cached=cached))
        self.assertEqual(len(GRID), 33)
        self.assertEqual(len(resumed), 33)
        self.assertEqual({r["setting"] for r in resumed}, GRID)
        self.assertEqual(sum(r["fit_status"] == "reused" for r in resumed), 13)
        self.assertFalse(any(r["mixed_side_zones"] for r in resumed if r["setting"] not in BASE))
        pd.testing.assert_frame_equal(pd.DataFrame(fresh).drop(columns="fit_status"),
                                      pd.DataFrame(resumed).drop(columns="fit_status"))

    def test_thin_book_preserves_grid(self):
        x = np.column_stack((np.arange(9), [-1]*4 + [1]*5, np.ones(9)))
        with threadpool_limits(1):
            results = list(side_partitions(x, np.arange(9)))
        self.assertEqual(len(results), 20)
        status = {key: flag for key, _, flag in results}
        self.assertEqual(status["kmeans_k10"], "insufficient_levels")
        frame = pd.DataFrame(dict(minute=["2023-10-02"], setting=["gmm_k3_full"],
            volume_coverage=1., sides_scored=2, mixed_side_zones=0, zones=6,
            noise_fraction=0., within_side_silhouette=.9, fit_status="unconverged"))
        self.assertEqual(daily_scores(frame).quality.iloc[0], 0.)
