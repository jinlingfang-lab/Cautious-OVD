"""Detector wrappers for zero-shot OVD and closed-set anchor baselines."""

from src.detectors.base import BaseDetector, DetectionResult
from src.detectors.factory import build_detector

__all__ = ["BaseDetector", "DetectionResult", "build_detector"]
