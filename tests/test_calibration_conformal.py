"""Unit tests for leak-free splitting, M0-M5 calibration, and C0-C3 conformal risk control."""

import unittest

import numpy as np

from src.calibration import CALIBRATORS, sigmoid
from src.conformal import (
    QualityWeightedCRC,
    SplitConformalRiskController,
    image_fnr_at_threshold,
)
from src.data.schema import ImageRecord
from src.data.splits import assert_disjoint_splits, build_bdd_splits
from src.metrics import binary_nll, detection_ece


def _make_record(image_id: str, weather: str = "clear", tod: str = "daytime") -> ImageRecord:
    return ImageRecord(
        image_id=image_id,
        path=f"/tmp/{image_id}",
        width=1280,
        height=720,
        dataset="bdd100k",
        weather=weather,
        timeofday=tod,
    )


class TestSplitsCalibrationConformal(unittest.TestCase):
    def test_disjoint_splits_catches_image_and_scene_leakage(self):
        train = [_make_record(f"sceneA-{i:04d}.jpg") for i in range(10)]
        val = [
            _make_record("sceneB-0001.jpg", "clear", "daytime"),
            _make_record("sceneC-0001.jpg", "clear", "night"),
            _make_record("sceneD-0001.jpg", "rainy", "daytime"),
            _make_record("sceneE-0001.jpg", "foggy", "daytime"),
        ]
        splits = build_bdd_splits(train, val, cal_size=5, seed=42)
        self.assertEqual(len(splits["cal_clean"]), 5)
        self.assertEqual(len(splits["test_shift_night"]), 1)

        with self.assertRaises(AssertionError):
            assert_disjoint_splits({"cal_clean": [train[0]], "test_id_clear_day": [train[0]]})
        with self.assertRaises(AssertionError):
            assert_disjoint_splits(
                {
                    "cal_clean": [_make_record("shared01-0001.jpg")],
                    "test_id_clear_day": [_make_record("shared01-0002.jpg")],
                }
            )

    def test_m4_outperforms_m1_under_scale_and_quality_bias(self):
        rng = np.random.default_rng(7)

        def make_data(n: int):
            raw_logit = rng.normal(0.0, 1.1, size=n)
            scores = sigmoid(raw_logit)
            norm_area = np.exp(rng.uniform(np.log(2e-4), np.log(8e-2), size=n))
            aspect_ratio = np.exp(rng.normal(0.0, 0.3, size=n))
            center_dist = rng.uniform(0.0, 0.6, size=n)
            quality = rng.normal(loc=np.array([4.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.2]), size=(n, 7))
            true_logit = (
                0.8 * raw_logit
                + 0.7 * (np.log(norm_area) + 5.5)
                + 0.9 * (quality[:, 0] - 4.0)
                - 1.2 * (quality[:, 5] - 0.02) * 10.0
            )
            is_tp = (rng.uniform(size=n) < sigmoid(true_logit)).astype(np.int64)
            return {
                "scores": scores,
                "class_ids": rng.integers(0, 5, size=n),
                "norm_area": norm_area,
                "aspect_ratio": aspect_ratio,
                "center_dist": center_dist,
                "quality": quality,
                "prompt_score_std": rng.uniform(0.01, 0.2, size=n),
                "prompt_iou_agree": rng.uniform(0.3, 1.0, size=n),
                "is_tp": is_tp,
            }

        train_rec = make_data(1200)
        test_rec = make_data(1200)

        preds = {}
        for key, cls in CALIBRATORS.items():
            cal = cls().fit(train_rec)
            p = cal.predict(test_rec)
            self.assertEqual(p.shape, (1200,))
            self.assertTrue(np.all(p >= 0.0) and np.all(p <= 1.0))
            preds[key] = p

        self.assertLess(
            binary_nll(preds["M4"], test_rec["is_tp"]),
            binary_nll(preds["M1"], test_rec["is_tp"]),
        )
        self.assertLess(
            detection_ece(preds["M4"], test_rec["is_tp"]),
            detection_ece(preds["M1"], test_rec["is_tp"]),
        )

    def test_split_crc_empirical_risk_guarantee_and_weighted_crc(self):
        rng = np.random.default_rng(123)
        alpha = 0.15
        empirical_fnrs = []
        for _ in range(50):
            # Exchangeable calibration + test images with 3 GTs each.
            all_gt = [rng.uniform(0.0, 1.0, size=3) for _ in range(200)]
            cal_gt = all_gt[:100]
            test_gt = all_gt[100:]
            crc = SplitConformalRiskController(alpha=alpha).fit(cal_gt)
            empirical_fnrs.append(float(image_fnr_at_threshold(test_gt, crc.threshold).mean()))

        mean_fnr = float(np.mean(empirical_fnrs))
        self.assertLessEqual(mean_fnr, alpha + 0.02)

        # QualityWeightedCRC should lower threshold (more conservative) when target shifts to degraded quality.
        n_cal = 120
        cal_q = rng.normal(loc=0.0, scale=0.6, size=(n_cal, 7))
        # High quality -> high matched scores; degraded (negative q[0]) -> lower matched scores
        cal_gt = [
            np.clip(0.65 + 0.20 * cal_q[i, 0] + rng.normal(0.0, 0.05, size=3), 0.05, 0.99)
            for i in range(n_cal)
        ]
        tgt_degraded_q = rng.normal(loc=-1.8, scale=0.5, size=(100, 7))

        c_unweighted = SplitConformalRiskController(alpha=0.10).fit(cal_gt)
        c_weighted = QualityWeightedCRC(alpha=0.10).fit(cal_gt, cal_q, tgt_degraded_q)
        self.assertTrue(np.all(c_weighted.weights_ >= 0.1) and np.all(c_weighted.weights_ <= 10.0))
        self.assertLessEqual(c_weighted.threshold, c_unweighted.threshold)


if __name__ == "__main__":
    unittest.main()
