import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/models"))
from tick_recovery import indices, euros, ASSETS, EXTRA
from liquidity import OffGridPrices
from cluster_full import run


class RecoveryTest(unittest.TestCase):
    def test_crossings(self):
        for prices in [[19.995,20.,20.01],[49.99,50.,50.02]]:
            np.testing.assert_array_equal(np.diff(indices(prices)),[1,1])
            np.testing.assert_allclose(euros(indices(prices)),prices)
        with self.assertRaises(OffGridPrices):
            indices([20.005])

    def test_both_books(self):
        with TemporaryDirectory() as temp:
            for asset,boundary in zip(ASSETS+EXTRA,[20,50,50,100,50,10,100]):
                center=int(indices([boundary],asset)[0])
                path=Path(temp)/(asset+"_final_LOB.parquet.gzip")
                out=Path(temp)/asset
                prices=euros(np.arange(center-12,center+12),asset)
                np.testing.assert_array_equal(indices(prices,asset),np.arange(center-12,center+12))
                data=pd.DataFrame(dict(index=pd.date_range("2023-10-18 09:00",periods=2,freq="min").repeat(24),
                    price=np.tile(prices,2),size=np.tile(np.arange(1,25),2),
                    side=(["Buy"]*12+["Sell"]*12)*2))
                data.to_parquet(path,index=False)
                run(path,"2023-10-18","2023-10-18",out,band_grid=True)
                scores=pd.read_csv(out/"snapshots.csv")
                self.assertEqual(len(scores),64)
                self.assertNotIn("legacy",set(scores.setting))
                self.assertAlmostEqual(scores.future_available_1m.mean(),.5)
                cache=pd.read_parquet(out/"chunks/000000.parquet")
                np.testing.assert_allclose(cache.price,data.price)
