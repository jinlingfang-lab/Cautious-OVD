"""Unit tests for IoU matching, scale bucketing, and AP/mAP calculation."""

import unittest

import numpy as np

from src.matching import box_iou, match_image_detections, scale_bucket
from src.metrics import compute_ap, compute_map


class TestMatching(unittest.TestCase):
    def test_box_iou_and_empty_inputs(self):
        a = np.array([[0.0, 0.0, 10.0, 10.0], [10.0, 10.0, 20.0, 20.0]])
        b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]])
        iou = box_iou(a, b)
        self.assertEqual(iou.shape, (2, 2))
        self.assertAlmostEqual(iou[0, 0], 1.0, places=6)
        self.assertAlmostEqual(iou[0, 1], 50.0 / 150.0, places=6)
        self.assertEqual(box_iou(np.zeros((0, 4)), b).shape, (0, 2))

    def test_scale_bucket_thresholds(self):
        self.assertEqual(scale_bucket(30.0 * 30.0), 0)
        self.assertEqual(scale_bucket(32.0 * 32.0), 1)
        self.assertEqual(scale_bucket(95.0 * 95.0), 1)
        self.assertEqual(scale_bucket(96.0 * 96.0), 2)

    def test_greedy_one_to_one_matching(self):
        gt_boxes = np.array([[10.0, 10.0, 50.0, 50.0], [200.0, 200.0, 230.0, 230.0]])
        gt_classes = np.array([2, 0])
        # Two overlapping predictions for the same class-2 GT; only highest score is TP.
        pred_boxes = np.array(
            [
                [10.0, 10.0, 50.0, 50.0],
                [11.0, 10.0, 51.0, 50.0],
                [200.0, 200.0, 230.0, 230.0],
            ]
        )
        pred_scores = np.array([0.65, 0.90, 0.80])
        pred_classes = np.array([2, 2, 1])  # class 1 does not match class 0 GT

        res = match_image_detections(
            pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes, (640, 480), iou_threshold=0.5
        )
        np.testing.assert_array_equal(res["is_tp"], np.array([0, 1, 0], dtype=np.int8))
        self.assertEqual(int(res["gt_matched_pred_idx"][0]), 1)
        self.assertAlmostEqual(float(res["gt_matched_scores"][0]), 0.90, places=5)
        self.assertEqual(int(res["gt_matched_pred_idx"][1]), -1)
        self.assertAlmostEqual(float(res["gt_matched_scores"][1]), -1.0, places=5)

    def test_compute_ap_and_map(self):
        scores = np.array([0.9, 0.8, 0.7, 0.4])
        is_tp = np.array([1, 0, 1, 0])
        ap = compute_ap(scores, is_tp, num_gt=2)
        self.assertGreater(ap, 0.75)
        self.assertLessEqual(ap, 1.0)
        m = compute_map({0: (scores, is_tp, 2), 1: (np.array([0.9]), np.array([1]), 1)})
        self.assertAlmostEqual(m, 0.5 * (ap + 1.0), places=6)


if __name__ == "__main__":
    unittest.main()
