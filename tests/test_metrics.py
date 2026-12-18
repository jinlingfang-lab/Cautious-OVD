"""Unit tests for detection calibration, failure-detection, and bootstrap metrics."""

import math
import unittest

import numpy as np

from src.metrics import (
    binary_nll,
    bootstrap_ci,
    brier_score,
    detection_aurc,
    detection_ece,
    failure_auroc,
    scale_2d_detection_ece,
)


class TestMetrics(unittest.TestCase):
    def test_failure_auroc_cases(self):
        conf = np.array([0.9, 0.8, 0.2, 0.1])
        is_tp = np.array([1, 1, 0, 0])
        self.assertAlmostEqual(failure_auroc(conf, is_tp), 1.0, places=6)

        tie_conf = np.array([0.9, 0.5, 0.5, 0.1])
        tie_tp = np.array([1, 1, 0, 0])
        self.assertAlmostEqual(failure_auroc(tie_conf, tie_tp), 0.875, places=6)

        const_conf = np.full(6, 0.5)
        mixed_tp = np.array([1, 0, 1, 0, 1, 0])
        self.assertAlmostEqual(failure_auroc(const_conf, mixed_tp), 0.5, places=6)

        self.assertTrue(math.isnan(failure_auroc(np.array([0.8, 0.7]), np.array([1, 1]))))

    def test_aurc_and_calibration_errors(self):
        conf = np.array([0.9, 0.8, 0.7])
        mixed = np.array([1, 0, 1])
        self.assertAlmostEqual(detection_aurc(conf, mixed), 5.0 / 18.0, places=6)

        cal_conf = np.array([0.25] * 4 + [0.8] * 5)
        cal_tp = np.array([1, 0, 0, 0, 1, 1, 1, 1, 0])
        self.assertAlmostEqual(detection_ece(cal_conf, cal_tp, bins=15), 0.0, places=6)

        scales = np.array([0] * 4 + [2] * 5)
        self.assertAlmostEqual(scale_2d_detection_ece(cal_conf, scales, cal_tp, conf_bins=10), 0.0, places=6)
        self.assertGreater(brier_score(cal_conf, cal_tp), 0.0)
        self.assertGreater(binary_nll(cal_conf, cal_tp), 0.0)

    def test_bootstrap_ci(self):
        vals = np.array([0.05, 0.10, 0.15, 0.08, 0.12])
        ci = bootstrap_ci(vals, n_resamples=200, seed=7)
        self.assertAlmostEqual(ci["mean"], float(vals.mean()), places=6)
        self.assertLessEqual(ci["low"], ci["mean"])
        self.assertGreaterEqual(ci["high"], ci["mean"])


if __name__ == "__main__":
    unittest.main()
