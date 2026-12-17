import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/models"))
from cluster_report import asset_summary, matched, write_report
from cluster_walk_forward import evaluate


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.panel = pd.DataFrame([
            dict(asset=asset, day=day, setting=setting, quality=q if setting == "legacy" else .4,
                 mixed=0, noise=.1, coverage=.9, zones=6, both_sides=1., mixed_rate=0.,
                 silhouette=.5, ari=.5, minutes=minutes)
            for asset, q, minutes in [("A", .8, 400), ("B", .2, 1)]
            for day in pd.bdate_range("2023-10-02", periods=23)
            for setting in ("legacy", "dbscan_eps1.1_samples2")])

    def test_asset_weighting(self):
        # Remove most of B's dates. Each asset still receives half the weight.
        subset = self.panel[(self.panel.asset == "A") | (self.panel.day == self.panel.day.min())]
        _, summary = asset_summary(subset)
        self.assertAlmostEqual(summary.iloc[0].quality, .5)
        self.assertAlmostEqual(summary.iloc[1].gain, -.1)
        self.assertEqual(summary.iloc[1].beats_legacy, 1)

    def test_same_dates_and_complete_report(self):
        selections, tests, _ = evaluate(self.panel)
        detail, _, comparison = matched(self.panel, tests)
        self.assertTrue(comparison.sessions.eq(10).all())
        self.assertTrue(comparison.asset_days.eq(20).all())
        self.assertFalse(detail.day.eq(self.panel.day.max()).any())
        with TemporaryDirectory() as folder:
            out = Path(folder)
            audit = pd.DataFrame(dict(minutes=[9200, 23], skipped=[0, 0]))
            write_report(out, self.panel, audit, selections, tests, 2)
            self.assertIn("Held-out results", (out / "report.html").read_text(encoding="utf-8"))
            self.assertEqual(len(pd.read_csv(out / "fixed_settings_days.csv")), 20)
