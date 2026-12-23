"""Small checks and manuscript-level regression tests. Run with Python unittest."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from calibration import delayed
from protocol import DATA, SEEDS, apply_offsets, calibrate, matched, shortfall
from replay import evaluate, summarize, verify


class Methods(unittest.TestCase):
    def test_no_compensation(self):
        observed = np.array([12] * 5 + [7] * 5 + [4] * 5)
        self.assertAlmostEqual(shortfall(np.full(15, 10), observed), .75)

    def test_calibration(self):
        observations = np.arange(1., 11.)
        predictions = np.ones((10, 2))
        offset = calibrate(observations, predictions)
        self.assertEqual(offset[5], 9)
        median, reserve = apply_offsets(predictions, offset)
        self.assertTrue((median <= reserve[:, 4]).all())
        self.assertTrue((reserve == np.maximum(0, predictions[:, 1:] + offset[1:])).all())

    def test_ties_and_range(self):
        x = np.array([[.81, .91, .91, .97]])
        y = np.array([[.1, .2, .3, .5]])
        self.assertAlmostEqual(matched(x, y, .91)[0], .2)
        self.assertAlmostEqual(matched(x, y, .94)[0], .35)
        self.assertTrue(np.isnan(matched(x, y, .98)[0]))
        self.assertTrue(np.isnan(matched(x, y, .80)[0]))

    def test_label_delay(self):
        seconds = np.arange(80) * 60
        initial = np.zeros(100)
        forecast = np.zeros(len(seconds))
        truth = np.ones(len(seconds))
        for reserves in delayed(initial, forecast, truth, seconds):
            self.assertTrue((reserves[:15] == 0).all())
            self.assertGreater(reserves[-1], 0)
        initial = np.arange(100, dtype=float)
        rolling, _ = delayed(initial, forecast, truth * 101, seconds)
        self.assertEqual(rolling[14], 90)
        self.assertEqual(rolling[15], 91)


class Paper(unittest.TestCase):
    def test_release(self):
        verify()
        splits = pd.read_csv(DATA / "splits.csv")
        self.assertEqual(int(splits.windows.sum()), 225797)
        test = splits[splits.stage == "test"]
        self.assertEqual((len(test), int(test.windows.sum())), (171, 75546))
        offsets = pd.read_csv(DATA / "offsets.csv")
        self.assertEqual(len(offsets), 226)
        self.assertEqual(set(offsets.seed), set(SEEDS))
        self.assertTrue((np.diff(offsets.iloc[:, 4:].values, axis=1) >= 0).all())

    def test_scores(self):
        frame = summarize().query("design == 'expanded' and model == 'C-seq-aug'")
        smart = frame.query("schedule == 'smart'").set_index("group")
        self.assertAlmostEqual(smart.loc["all", "loss90"], .01638, places=5)
        self.assertAlmostEqual(smart.loc["all", "coverage"], .8997, places=4)
        self.assertEqual(smart.loc["large", "windows"], 11067)
        self.assertAlmostEqual(smart.loc["large", "coverage"], .6510, places=4)
        self.assertAlmostEqual(smart.loc["large", "per_miss"], .16800, places=5)
        self.assertAlmostEqual(smart.loc["all", "dual_skill"], .4017, places=4)

    def test_bootstrap(self):
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch)
            matches = evaluate(output)
            gaps = pd.read_csv(output / "contrasts.csv")
            loss = pd.read_csv(output / "loss_changes.csv")
        wide = loss.query("comparator == 'D-seq-aug-wide'").set_index("schedule")
        self.assertAlmostEqual(wide.loc["fixed", "change_pct"], -42.08, places=2)
        self.assertAlmostEqual(wide.loc["smart", "change_pct"], -37.17, places=2)
        focus = matches.query("comparator == 'B'")
        self.assertEqual(len(focus), 24)
        smart = focus.query("schedule == 'smart' and target == .95")
        self.assertTrue((smart.hi_pct < 0).all())
        one = smart.query("days == 1 and sampling == 'paired'").iloc[0]
        np.testing.assert_allclose([one.change_pct, one.lo_pct, one.hi_pct],
                                   [-14.65767, -19.63690, -4.07911], atol=5e-6)
        fixed = focus.query("schedule == 'fixed' and target == .90")
        self.assertTrue(fixed.lo_pct.isna().all())
        self.assertTrue((fixed.support < .95).all())
        self.assertEqual(len(gaps), 12)
        self.assertTrue(((gaps.lo_pp < 0) & (gaps.hi_pp > 0)).all())
        original = matches.query("sampling == 'original' and schedule == 'smart'")
        self.assertAlmostEqual(original.iloc[0].change_pct, -18.14, places=2)
        self.assertTrue(np.isnan(original.iloc[1].change_pct))


if __name__ == "__main__":
    unittest.main()
