import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/models"))
from walk_forward import folds, samples


class WalkForwardTests(unittest.TestCase):
    def test_panel(self):
        dates = pd.date_range("2023-10-02", periods=10).repeat(2)[::-1]
        for rolling in (True, False):
            seen = set()
            for i, (a, b, c) in enumerate(folds(dates, 4, 2, 2, rolling)):
                self.assertEqual(len(a), 8 if rolling else 8 + 4*i)
                self.assertLess(max(dates[a]), min(dates[b]))
                self.assertLess(max(dates[b]), min(dates[c]))
                self.assertFalse(seen.intersection(dates[c]))
                seen.update(dates[c])
            self.assertEqual(len(seen), 4)

    def test_same_time_and_no_future_inputs(self):
        times = pd.date_range("2023-10-02 09:00", periods=101, freq="min")
        bars = pd.DataFrame(10., index=times, columns=["Open","High","Low","Close","Volume"])
        labels = pd.DataFrame(dict(index=[times[99]], price_min=[10.], price_max=[11.], size=[1]))
        t, x, y, *_ = next(samples(bars, labels, 2))
        self.assertEqual(t, times[99])
        np.testing.assert_allclose(y[-1], [.5, .75])
        bars.iloc[100] = 1000
        np.testing.assert_equal(x, next(samples(bars, labels, 2))[1])


if __name__ == "__main__":
    unittest.main()
