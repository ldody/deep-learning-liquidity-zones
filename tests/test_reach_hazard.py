import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/models'))
from reach_hazard import event_rows, visible


class HazardTest(unittest.TestCase):
    def test_visibility_requires_matching_minute_side_and_interval(self):
        t = pd.date_range('2023-10-18 10:00', periods=5, freq='min')
        z = pd.DataFrame(dict(minute=t[[2,1,3,1]], side=[-1,1,1,1],
                              lower=[95.,101.,93.,95.], upper=[96.,102.,94.,96.]))
        found = visible(z,t,np.ones(5),np.full(5,96.),np.full(5,100.))
        np.testing.assert_array_equal(found,[False,True,False,False,False])

    def test_first_contact_and_prior_minute_only(self):
        t = pd.date_range('2023-10-18 09:00', periods=100, freq='min')
        m = pd.DataFrame(dict(asset='X',valid=True,spread=2.,imbalance=0.),index=t)
        z = pd.DataFrame(dict(minute=t[[30,32,61]],side=1,lower=95.,upper=96.))
        bars = pd.DataFrame(dict(Close=100+.1*np.sin(np.arange(100))),index=t)
        lo,hi = np.full(6,95.),np.full(6,96.)
        rows, audit = event_rows(m,z,bars,np.full(6,30),np.full(6,60),
            [(lo,hi),(lo,hi)], [np.array([1,3,4,2,-4,16]),np.array([-5,2,4,-1,-4,20])],
            np.array([5,5,5,1,4,20]),np.ones(6))
        self.assertEqual(audit,dict(pairs=6,risk_minutes=27,ties=1,discordant=2))
        self.assertEqual(rows.elapsed.tolist(),[1,2])
        self.assertEqual(rows.y.tolist(),[1.,0.])
        self.assertEqual(rows.visibility.tolist(),[1,-1])


if __name__ == '__main__':
    unittest.main()
