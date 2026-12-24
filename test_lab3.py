import unittest
import numpy as np
import pandas as pd

import lab3


class TestLab3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.abc, cls.iris, cls.samples, cls.groups, cls.tables = lab3.compute()

    def test_data_shapes_and_seed(self):
        self.assertEqual(self.abc.shape, (1000, 3))
        self.assertTrue(self.abc["B"].between(-3, 3).all())
        self.assertEqual(self.iris.shape, (150, 5))
        self.assertFalse(self.iris.isna().any().any())
        self.assertEqual(self.tables["species_counts"]["n"].to_dict(),
                         {"setosa": 50, "versicolor": 50, "virginica": 50})
        again = lab3.compute()
        pd.testing.assert_frame_equal(self.abc, again[0])

    def test_manual_stats(self):
        sample = [np.nan, 3.0, 1.0, -1.0]
        res = lab3.describe_series(sample)
        self.assertEqual(res["n"], 3)
        self.assertEqual(res["min"], -1.0)
        self.assertEqual(res["max"], 3.0)
        self.assertAlmostEqual(res["mean"], 1.0)
        self.assertAlmostEqual(res["median"], 1.0)
        self.assertAlmostEqual(res["std"], 2.0)
        self.assertAlmostEqual(res["iqr"], 2.0)

        s = self.tables["summary"]
        self.assertEqual(s.loc[["A", "B", "C"], "std"].idxmax(), "C")
        self.assertEqual(s.loc[lab3.FEATURES, "iqr"].idxmax(), "petal_length")
        self.assertAlmostEqual(s.loc["petal_length", "iqr"], 3.5)

    def test_correlation_matches_numpy(self):
        corr = self.tables["correlations"]
        expected = np.corrcoef(self.iris[lab3.FEATURES].to_numpy().T)
        np.testing.assert_allclose(corr.to_numpy(), expected, atol=1e-12)
        f1, f2, r = lab3.max_corr_pair(corr)
        self.assertEqual((f1, f2), ("petal_length", "petal_width"))
        self.assertAlmostEqual(r, 0.962865431402796, places=10)

    def test_ecdf_and_threshold(self):
        xs = [3, 1, 3, 4]
        self.assertEqual([lab3.ecdf_value(xs, t) for t in (0, 1, 2, 3, 5)],
                         [0.0, 0.25, 0.25, 0.75, 1.0])
        thr = self.tables["threshold_4cm"]
        self.assertEqual(thr["count_le_4"].to_dict(), {"setosa": 50, "versicolor": 16, "virginica": 0})
        self.assertEqual(thr.loc["versicolor", "count_eq_4"], 5)
        np.testing.assert_allclose(thr["ecdf_at_4"], thr["fraction_le_4"])

        meds = self.tables["ecdf_medians"]
        self.assertTrue((meds["F_left"] <= 0.5).all())
        self.assertTrue((meds["F_at_median"] >= 0.5).all())

    def test_bootstrap(self):
        boot = self.tables["bootstrap"]
        self.assertEqual(boot.shape, (1000, 2))
        bstat = self.tables["bootstrap_summary"]
        self.assertGreater(bstat.loc["median", "std"], bstat.loc["mean", "std"])


if __name__ == "__main__":
    unittest.main()
