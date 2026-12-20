"""Unit tests for leak-free splitting, M0-M5 calibration, and C0-C3 conformal risk control."""

import json
from pathlib import Path
import unittest

import numpy as np

from src.calibration import CALIBRATORS, sigmoid
from src.conformal import (
    MondrianConformalRiskController,
    QualityWeightedCRC,
    SplitConformalRiskController,
    filter_detectable_gt,
    fppi_at_threshold,
    image_fnr_at_threshold,
)
from src.data.schema import ImageRecord
from src.data.splits import assert_disjoint_splits, build_bdd_splits, split_calibration_rows
from src.detectors.grounding_dino import build_prompt_positive_map
from src.metrics import binary_nll, brier_score, detection_ece, failure_auroc, paired_image_bootstrap_ci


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
            box_rng = np.random.default_rng(99 + n)
            return {
                "scores": scores,
                "class_ids": rng.integers(0, 5, size=n),
                "norm_area": norm_area,
                "aspect_ratio": aspect_ratio,
                "center_dist": center_dist,
                "quality": quality,
                "prompt_score_std": rng.uniform(0.01, 0.2, size=n),
                "prompt_iou_agree": rng.uniform(0.3, 1.0, size=n),
                "box_cx": box_rng.uniform(0.1, 0.9, size=n),
                "box_cy": box_rng.uniform(0.1, 0.9, size=n),
                "box_w": np.clip(np.sqrt(norm_area * aspect_ratio), 0.01, 0.9),
                "box_h": np.clip(np.sqrt(norm_area / aspect_ratio), 0.01, 0.9),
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

        # Outlier quality values outside [-3, 3] sigma must not explode M6 logits.
        outlier_test = {
            "scores": np.array([0.5, 0.5]),
            "class_ids": np.array([0, 0]),
            "norm_area": np.array([0.01, 0.01]),
            "aspect_ratio": np.array([1.0, 1.0]),
            "center_dist": np.array([0.1, 0.1]),
            "quality": np.array([[4.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.2], [4.0, 0.5, 0.2, 0.1, 0.05, 50.0, 0.2]]),
            "prompt_score_std": np.array([0.05, 0.05]),
            "prompt_iou_agree": np.array([0.8, 0.8]),
        }
        m6_fitted = CALIBRATORS["M6"]().fit(
            {
                **outlier_test,
                "scores": np.array([0.2, 0.8, 0.3, 0.7]),
                "class_ids": np.array([0, 0, 1, 1]),
                "norm_area": np.array([0.005, 0.02, 0.01, 0.03]),
                "aspect_ratio": np.array([1.0, 1.2, 0.9, 1.1]),
                "center_dist": np.array([0.1, 0.2, 0.15, 0.25]),
                "quality": np.array(
                    [
                        [4.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.2],
                        [4.5, 0.5, 0.2, 0.1, 0.05, 0.01, 0.2],
                        [3.8, 0.5, 0.2, 0.1, 0.05, 0.03, 0.2],
                        [4.2, 0.5, 0.2, 0.1, 0.05, 0.02, 0.2],
                    ]
                ),
                "prompt_score_std": np.array([0.02, 0.08, 0.03, 0.09]),
                "prompt_iou_agree": np.array([0.7, 0.9, 0.75, 0.95]),
                "is_tp": np.array([0, 1, 0, 1]),
            }
        )
        p_out = m6_fitted.predict(outlier_test)
        self.assertTrue(np.all(np.isfinite(p_out)) and p_out[1] > 1e-4)

    def test_grounding_dino_positive_map_and_conformal_helpers(self):
        prompts = ["pedestrian", "traffic light"]
        text_prompt = "pedestrian. traffic light."
        # [CLS]=101, pedestrian=2001, .=1012, traffic=3001, light=3002, .=1012, [SEP]=102
        input_ids = [101, 2001, 1012, 3001, 3002, 1012, 102]
        offsets = [(0, 0), (0, 10), (10, 11), (12, 19), (20, 25), (25, 26), (0, 0)]
        pos_map = build_prompt_positive_map(
            text_prompt=text_prompt,
            prompts=prompts,
            input_ids=input_ids,
            offsets=offsets,
            special_ids={101, 102},
            dot_token_id=1012,
        )
        self.assertEqual(pos_map.shape, (2, 7))
        self.assertAlmostEqual(float(pos_map[0, 1]), 1.0)
        self.assertAlmostEqual(float(pos_map[1, 3]), 0.5)
        self.assertAlmostEqual(float(pos_map[1, 4]), 0.5)

        gt_filtered = filter_detectable_gt([np.array([0.8, -1.0, 0.3]), np.array([-1.0])], conditional=True)
        self.assertEqual(len(gt_filtered[0]), 2)
        self.assertEqual(len(gt_filtered[1]), 0)
        fppi = fppi_at_threshold([np.array([0.9, 0.4, 0.1])], [np.array([1, 0, 0])], threshold=0.3)
        self.assertAlmostEqual(float(fppi[0]), 1.0)

    def test_split_calibration_rows_disjoint_and_new_baselines(self):
        rows = [{"image_id": f"scene{i % 6:02d}-{i:04d}.jpg", "val": i} for i in range(24)]
        fit_r, crc_r = split_calibration_rows(rows, fit_fraction=0.5, seed=42)
        self.assertGreater(len(fit_r), 0)
        self.assertGreater(len(crc_r), 0)
        fit_ids = {r["image_id"] for r in fit_r}
        crc_ids = {r["image_id"] for r in crc_r}
        self.assertTrue(fit_ids.isdisjoint(crc_ids))

        # Isotonic baseline produces bounded non-decreasing predictions.
        rng = np.random.default_rng(11)
        scores = rng.uniform(0.0, 1.0, size=200)
        is_tp = (rng.uniform(0.0, 1.0, size=200) < scores).astype(np.int64)
        iso = CALIBRATORS["M_iso"]().fit({"scores": scores, "is_tp": is_tp})
        grid = np.linspace(0.0, 1.0, 21)
        preds = iso.predict({"scores": grid})
        self.assertTrue(np.all(preds >= 0.0) and np.all(preds <= 1.0))
        self.assertTrue(np.all(np.diff(preds) >= -1e-12))

        # Mondrian CRC produces valid per-class thresholds and summary metrics.
        gt_s = [np.array([0.9, 0.2]), np.array([0.8, 0.7])] * 15
        gt_c = [np.array([0, 1]), np.array([0, 1])] * 15
        m_crc = MondrianConformalRiskController(alpha=0.10, min_class_images=10).fit(gt_s, gt_c)
        self.assertIn(0, m_crc.class_thresholds)
        self.assertIn(1, m_crc.class_thresholds)
        fnrs, fdrs, fppis, cov = m_crc.eval_metrics(
            gt_s, [np.array([1, 0]), np.array([1, 1])] * 15, gt_c, gt_s, gt_c
        )
        self.assertEqual(len(fnrs), 30)
        self.assertTrue(0.0 <= cov <= 1.0)

        # Paired bootstrap detects clear negative delta (b < a).
        ci = paired_image_bootstrap_ci(np.ones(40) * 0.5, np.ones(40) * 0.3, n_resamples=200, seed=7)
        self.assertAlmostEqual(ci["mean"], -0.2, places=6)
        self.assertLess(ci["high"], 0.0)

    def test_unconditional_fnr_identity_and_c4_persistence(self):
        raw_gt = [np.array([-1.0, 0.2, 0.9])]
        tau = 0.5
        rc = float((raw_gt[0] >= 0.0).mean())
        cond_gt = filter_detectable_gt(raw_gt, conditional=True)
        self.assertEqual(len(cond_gt[0]), 2)

        fnr_cond = float(image_fnr_at_threshold(cond_gt, tau).mean())
        fnr_uncond = float(image_fnr_at_threshold(raw_gt, tau).mean())
        self.assertAlmostEqual(rc, 2.0 / 3.0, places=6)
        self.assertAlmostEqual(fnr_cond, 0.5, places=6)
        self.assertAlmostEqual(fnr_uncond, 2.0 / 3.0, places=6)
        self.assertAlmostEqual(fnr_uncond, 1.0 - rc * (1.0 - fnr_cond), places=6)

        gt_s = [np.array([0.9, 0.2]), np.array([0.8, 0.7])] * 15
        gt_c = [np.array([0, 1]), np.array([0, 1])] * 15
        m_crc = MondrianConformalRiskController(alpha=0.10, min_class_images=10).fit(gt_s, gt_c)
        serialized = {str(k): float(v) for k, v in sorted(m_crc.class_thresholds.items())}
        self.assertTrue(len(serialized) > 0)
        self.assertTrue(all(isinstance(k, str) and isinstance(v, float) and np.isfinite(v) for k, v in serialized.items()))

        summary_path = Path("outputs/yolo-world-l/summary.json")
        if summary_path.exists():
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            night_ctrl = data["conformal"]["test_shift_night"]
            c4_thresholds = night_ctrl["C4_mondrian_crc_M6"].get("class_thresholds", {})
            self.assertTrue(len(c4_thresholds) > 0)
            for prefix in ("C0_", "C1_", "C2_", "C3_", "C4_"):
                ckey = next(k for k in night_ctrl if k.startswith(prefix))
                uf = night_ctrl[ckey].get("unconditional_fnr")
                self.assertIsNotNone(uf)
                self.assertTrue(np.isfinite(float(uf)))

    def test_kuppers_box_geometry_calibrator(self):
        rng = np.random.default_rng(2020)

        def make_geom(n: int, include_box: bool = True):
            raw_logit = rng.normal(0.0, 1.0, size=n)
            scores = sigmoid(raw_logit)
            cx = rng.uniform(0.05, 0.95, size=n)
            cy = rng.uniform(0.05, 0.95, size=n)
            w = rng.uniform(0.02, 0.45, size=n)
            h = rng.uniform(0.02, 0.45, size=n)
            true_logit = 0.7 * raw_logit + 2.8 * (w - 0.22) + 2.2 * (h - 0.22) - 1.8 * (cx - 0.5)
            is_tp = (rng.uniform(size=n) < sigmoid(true_logit)).astype(np.int64)
            rec = {
                "scores": scores,
                "norm_area": np.clip(w * h, 1e-6, 1.0),
                "aspect_ratio": np.clip(w / np.clip(h, 1e-4, None), 1e-3, 1e3),
                "center_dist": np.hypot(cx - 0.5, cy - 0.5),
                "is_tp": is_tp,
            }
            if include_box:
                rec.update({"box_cx": cx, "box_cy": cy, "box_w": w, "box_h": h})
            return rec

        tr = make_geom(1200, include_box=True)
        te = make_geom(1200, include_box=True)
        m1 = CALIBRATORS["M1"]().fit(tr).predict(te)
        mk = CALIBRATORS["M_kuppers"]().fit(tr).predict(te)
        self.assertTrue(np.all(mk >= 0.0) and np.all(mk <= 1.0))
        self.assertLess(binary_nll(mk, te["is_tp"]), binary_nll(m1, te["is_tp"]))
        self.assertLess(brier_score(mk, te["is_tp"]), brier_score(m1, te["is_tp"]))
        self.assertGreater(failure_auroc(mk, te["is_tp"]), failure_auroc(m1, te["is_tp"]))
        small_mask = te["box_w"] < 0.15
        large_mask = te["box_w"] > 0.30
        self.assertLess(
            detection_ece(mk[small_mask], te["is_tp"][small_mask]),
            detection_ece(m1[small_mask], te["is_tp"][small_mask]),
        )
        self.assertLess(
            detection_ece(mk[large_mask], te["is_tp"][large_mask]),
            detection_ece(m1[large_mask], te["is_tp"][large_mask]),
        )

        # Legacy fallback without explicit box_* keys must stay finite and bounded.
        tr_fb = make_geom(200, include_box=False)
        te_fb = make_geom(100, include_box=False)
        mk_fb = CALIBRATORS["M_kuppers"]().fit(tr_fb).predict(te_fb)
        self.assertEqual(mk_fb.shape, (100,))
        self.assertTrue(np.all(np.isfinite(mk_fb)) and np.all(mk_fb >= 0.0) and np.all(mk_fb <= 1.0))

    def test_multiseed_splits_produce_distinct_disjoint_partitions(self):
        rows = [{"image_id": f"sc{i // 2:02d}-{i:04d}.jpg", "val": i} for i in range(40)]
        signatures = set()
        for seed in [42, 0, 1, 2, 3]:
            fit_r, crc_r = split_calibration_rows(rows, fit_fraction=0.5, seed=seed)
            fit_ids = frozenset(r["image_id"] for r in fit_r)
            crc_ids = frozenset(r["image_id"] for r in crc_r)
            self.assertTrue(fit_ids.isdisjoint(crc_ids))
            fit_sc = {r["image_id"].split("-")[0] for r in fit_r}
            crc_sc = {r["image_id"].split("-")[0] for r in crc_r}
            self.assertTrue(fit_sc.isdisjoint(crc_sc))
            signatures.add(fit_ids)
        self.assertGreaterEqual(len(signatures), 4)


if __name__ == "__main__":
    unittest.main()
