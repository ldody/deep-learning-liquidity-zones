import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / folder) for folder in ("models", "analysis")]
from cluster_comparison import agreement
from clustering import HDBSCAN_model
from clustering_preprocessing import ClusteringPreprocess
from clustering_analysis_preprocessing import ClusteringAnalysisPreprocess, first_crossings, trading_minutes
from walk_forward import samples


class FastPaths(unittest.TestCase):
    def test_legacy_metric(self):
        model = HDBSCAN_model(0.01)
        x = np.array([[1, 1, .5], [1.03, 1, .7], [1.04, -1, .7]])
        expected = [[model.custom_metric(a, b) for b in x] for a in x]
        np.testing.assert_allclose(model.distances(x), expected)

    def test_ari(self):
        rng = np.random.default_rng(9)
        for k in (0, 1, 5, 20):
            a, b = rng.integers(-1, k, (2, 100))
            self.assertAlmostEqual(agreement(a, b), adjusted_rand_score(a, b))
            self.assertEqual(agreement(a, a), 1)

    def test_peak_weights(self):
        from sklearn.neighbors import KernelDensity
        data = pd.DataFrame(dict(index=0, price=np.arange(10.), size=np.arange(1, 11),
                                 side=["Buy"]*5 + ["Sell"]*5))
        obj = ClusteringPreprocess.__new__(ClusteringPreprocess)
        frame = obj.LOB_preprocessing(data, {"Tick_step": 1, "range": 10})
        density = []
        for _, group in data.groupby("side"):
            expanded = np.repeat(group.price.to_numpy(), group["size"].to_numpy())
            model = KernelDensity(bandwidth=1.5).fit(expanded[:, None])
            density.extend(np.exp(model.score_samples(group.price.to_numpy()[:, None])) * group["size"])
        expected = (density - np.min(density)) / np.ptp(density)
        np.testing.assert_allclose(frame.smoothed_size.iloc[:10], expected)

    def test_crossings_and_weekend(self):
        times = pd.to_datetime(["2023-10-06 17:29", "2023-10-06 17:30",
                                "2023-10-09 09:00", "2023-10-09 09:01"])
        bars = pd.DataFrame({"Local Time": times, "Low": [5, 4, 3, 2], "High": [6, 7, 8, 9]})
        zones = pd.DataFrame(dict(index=times.repeat(4), side=[1, -1, 1, -1]*4,
                                  price_min=[2, 8, .5, 10]*4, price_max=[3, 9, 1, 11]*4))
        obj = ClusteringAnalysisPreprocess.__new__(ClusteringAnalysisPreprocess)
        expected = [obj.cross_detection(zone, bars.copy()) for _, zone in zones.iterrows()]
        found = first_crossings(bars, zones)
        pd.testing.assert_index_equal(found, pd.DatetimeIndex(expected), check_names=False)
        duration = [obj.calc_delta(t, end) if pd.notna(end) else np.nan
                    for t, end in zip(zones["index"], expected)]
        np.testing.assert_allclose(trading_minutes(zones["index"], found), duration)

    def test_windows_with_gaps_and_padding(self):
        t = pd.date_range("2023-10-02 09:00", periods=105, freq="min")
        bars = pd.DataFrame(10., index=t, columns=["Open", "High", "Low", "Close", "Volume"])
        zones = pd.DataFrame(dict(index=[t[0], t[99], t[99], t[103]],
                                  price_min=[8, 11, 9, 10], price_max=[9, 12, 10, 11],
                                  size=[5, 9, 10, 11]))
        rows = list(samples(bars, zones, 2))
        self.assertEqual([r[0] for r in rows], [t[99], t[103]])
        np.testing.assert_allclose(rows[0][2][-2:], [[.25, .5], [.75, 1]])
        self.assertTrue((rows[1][2][:-1] == 0).all())


if __name__ == "__main__":
    unittest.main()
