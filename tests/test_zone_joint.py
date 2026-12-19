import sys, unittest
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/models'))
from zone_joint import field


class FieldTest(unittest.TestCase):
    def test_reversal_and_symmetry(self):
        z = pd.DataFrame(dict(minute=[0,0,0],side=[1,-1,-1],mass=[100,80,120],
                              distance_ticks=[1,1,3],width=[1,1,1]))
        a = field(z).iloc[0]
        self.assertLess(a.leader,0)
        self.assertAlmostEqual(a.net,20/120)
        self.assertAlmostEqual(a.reinforcement,2*40*30/120**2)
        mirror = field(z.assign(side=-z.side,mass=z.mass*2)).iloc[0]
        for name in ['net','leader','reinforcement','opposition']:
            self.assertAlmostEqual(a[name],-mirror[name])

    def test_density(self):
        z = pd.DataFrame(dict(minute=[0,0],side=[1,-1],mass=[100,100],
                              distance_ticks=[1,1],width=[4,1]))
        self.assertGreater(field(z).net.iloc[0],0)
