import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/models"))
from cluster_walk_forward import evaluate, daily_scores


class TestClusteringWF(unittest.TestCase):
    def setUp(self):
        self.panel = pd.DataFrame([
            dict(asset="A", day=day, setting=setting, mixed=0,
                 quality=(0.9 if i < 9 else 0.44) if setting == "a" else 0.5)
            for i, day in enumerate(pd.bdate_range("2023-10-02", periods=22))
            for setting in ("a", "b")])

    def test_calendar_and_recalibration(self):
        selections, tests, _ = evaluate(self.panel)
        self.assertEqual(selections.groupby("strategy").size().to_dict(),
                         dict(expanding=10, expanding_2day=5, rolling=10, static=10))
        for _, group in tests.groupby("strategy"):
            self.assertEqual(list(group.day), list(self.panel.day.unique()[12:]))
        self.assertTrue((selections.validation_end < selections.test_start).all())
        self.assertTrue((selections.history_end < selections.validation_start).all())
        last = selections.groupby("strategy").last()
        self.assertEqual(last.loc["rolling", "history_sessions"], 10)
        self.assertEqual(last.loc["expanding", "history_sessions"], 19)
        self.assertEqual(last.loc["rolling", "setting"], "b")
        self.assertEqual(last.loc["expanding", "setting"], "a")
        self.assertEqual(set(tests[tests.strategy == "static"].setting), {"a"})

    def test_future_cannot_affect_first_choice(self):
        before = evaluate(self.panel)[0]
        self.panel.loc[self.panel.day >= self.panel.day.unique()[12], "quality"] = 0.2
        after = evaluate(self.panel)[0]
        pd.testing.assert_frame_equal(before[before.fold == 1], after[after.fold == 1])

    def test_incomplete_grid_and_collapse(self):
        rows = pd.DataFrame(dict(minute=["2023-10-02","2023-10-02","2023-10-03"],
            setting=["a","b","a"], volume_coverage=1., sides_scored=0, mixed_side_zones=0,
            zones=2, noise_fraction=0., within_side_silhouette=float("nan")))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            daily_scores(rows)
        self.assertTrue(daily_scores(rows.iloc[:2]).quality.eq(0).all())

    def test_short_panel(self):
        with self.assertRaisesRegex(ValueError, "13 sessions"):
            evaluate(self.panel.iloc[:24])


if __name__ == "__main__":
    unittest.main()
