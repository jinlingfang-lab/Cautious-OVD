"""Detector factory dispatching OVD and closed-set baselines."""

from src.detectors.base import BaseDetector


def build_detector(
    name: str,
    device: str = "cuda",
    conf_threshold: float = 0.01,
    coco_to_canonical: dict[str, str] | None = None,
    canonical_to_id: dict[str, int] | None = None,
) -> BaseDetector:
    """Instantiate detector wrapper by canonical name."""
    key = name.lower().strip()
    if key == "yolo-world-s":
        from src.detectors.yolo_world import YOLOWorldDetector

        return YOLOWorldDetector("yolov8s-worldv2.pt", device=device, conf_threshold=conf_threshold)
    if key == "yolo-world-l":
        from src.detectors.yolo_world import YOLOWorldDetector

        return YOLOWorldDetector("yolov8l-worldv2.pt", device=device, conf_threshold=conf_threshold)
    if key == "grounding-dino-t":
        from src.detectors.grounding_dino import GroundingDINODetector

        return GroundingDINODetector(device=device, conf_threshold=conf_threshold)
    if key == "yolo11s":
        from src.detectors.yolo_closed import YOLOClosedDetector

        return YOLOClosedDetector(
            "yolo11s.pt",
            device=device,
            conf_threshold=conf_threshold,
            coco_to_canonical=coco_to_canonical or {},
            canonical_to_id=canonical_to_id or {},
        )
    raise ValueError(f"Unknown detector: {name}")
