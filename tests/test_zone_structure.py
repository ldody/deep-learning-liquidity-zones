import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/models"))
from zone_structure import Zone,relations,combine,guarded,select,overlap_share
from liquidity import PROTOCOL
from structure_report import sign_p,adjust


class StructureTests(unittest.TestCase):
    def test_replay_at_density_cutoff(self):
        import pandas as pd
        from liquidity import Liquidity
        from zone_structure import replay
        levels = pd.DataFrame(dict(side=[1,1,1,-1], price=[1,3,27,28], size=[3,4,35,10]))
        labels = np.array([0,0,-1,-1])
        book = Liquidity(levels, 1., {}, PROTOCOL)
        book.tick = 1.
        saved = book.score(labels, True)
        self.assertEqual(saved["retained"], 1)
        self.assertAlmostEqual(next(replay(book, labels))["quality"], saved["elc"])
        self.assertFalse(select([Zone(0,2,6.,2,0)], 36., 27, PROTOCOL)[0])

    def test_chain(self):
        zones=[Zone(0,8,10,2,1),Zone(1,4,20,2,2),Zone(3,3,5,1,3)]
        parents,n,p,a=relations(zones)
        self.assertEqual((len(parents),n,p,a),(2,3,0,0))
        self.assertEqual(combine(zones,parents),[Zone(0,8,35,5,1)])
        self.assertEqual(guarded(zones,40,30,PROTOCOL),[Zone(0,8,35,5,1)])

    def test_partial_and_adjacent(self):
        zones=[Zone(0,4,15,2,1),Zone(2,6,10,2,2),Zone(7,7,5,1,3)]
        self.assertEqual(relations(zones),({},0,1,1))
        self.assertEqual(len(select(zones,30,40,PROTOCOL)[1]),2)

    def test_wide_parent(self):
        zones=[Zone(0,14,10,2,1),Zone(3,4,20,2,2)]
        self.assertEqual(guarded(zones,30,20,PROTOCOL),zones)
        self.assertEqual(select(combine(zones,relations(zones)[0]),30,20,PROTOCOL)[1],[])

    def test_ambiguous_parent(self):
        zones=[Zone(0,8,10,2,1),Zone(2,9,15,2,2),Zone(3,3,5,1,3)]
        parents,n,p,_=relations(zones)
        self.assertEqual((n,p),(2,1))
        self.assertEqual(parents[zones[2]],zones[1])
        self.assertEqual(sum(z.mass for z in combine(zones,parents)),30)

    def test_affected_share(self):
        outer=Zone(0,10,10,2,1)
        first=Zone(1,5,10,2,2)
        second=Zone(3,7,10,2,3)
        adjacent=Zone(11,11,10,1,4)
        self.assertEqual(overlap_share([[outer,first,second,adjacent],[]]),.5)
        self.assertEqual(overlap_share([[outer],[first]]),0)
        self.assertEqual(overlap_share([[outer,first],[adjacent]]),1/3)
        self.assertEqual(overlap_share([[],[]]),0)

    def test_paired(self):
        self.assertEqual(sign_p(np.ones(10)),2/1024)
        self.assertEqual(sign_p(np.zeros(10)),1.)
        table=adjust([dict(p=v,block_p=v) for v in [.02,.01,.9]])
        np.testing.assert_allclose(table.p_holm,[.04,.03,.9])
