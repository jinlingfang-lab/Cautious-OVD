"""BDD100K detection label parser supporting legacy and Scalabel JSON layouts."""

import json
from pathlib import Path

from PIL import Image

from src.data.schema import ImageRecord

_BDD_SYNONYMS = {
    "person": "pedestrian",
    "pedestrian": "pedestrian",
    "rider": "rider",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "train": "train",
    "motor": "motorcycle",
    "motorcycle": "motorcycle",
    "bike": "bicycle",
    "bicycle": "bicycle",
    "traffic light": "traffic light",
    "traffic sign": "traffic sign",
}


def _resolve_image_size(img_path: Path, default_size: tuple[int, int]) -> tuple[int, int]:
    if img_path.exists():
        with Image.open(img_path) as im:
            return im.size
    return default_size


def resolve_bdd_paths(data_root: str | Path, split: str) -> tuple[Path | None, Path | None]:
    """Auto-discover (label_json_path, images_dir) across common BDD100K directory layouts."""
    root = Path(data_root)
    candidates = [
        # Layout A: Myszz/BDD100k zip structure (<split>/annotations/bdd100k_labels_images_<split>.json)
        (root / split / "annotations" / f"bdd100k_labels_images_{split}.json", root / split / "images"),
        # Layout B: official legacy structure
        (root / "labels" / f"bdd100k_labels_images_{split}.json", root / "images" / "100k" / split),
        # Layout C: det_20 structure
        (root / "labels" / "det_20" / f"det_{split}.json", root / "images" / "100k" / split),
    ]
    for lbl_path, img_dir in candidates:
        if lbl_path.exists() and img_dir.exists():
            return lbl_path, img_dir
    return None, None


def parse_bdd100k_labels(
    label_json_path: str | Path,
    images_dir: str | Path,
    class_to_id: dict[str, int],
    default_size: tuple[int, int] = (1280, 720),
    inspect_image_size: bool = False,
) -> list[ImageRecord]:
    """Parse BDD100K detection JSON (legacy or Scalabel) into ImageRecord list."""
    images_root = Path(images_dir)
    with open(label_json_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)

    items = raw.get("frames", []) if isinstance(raw, dict) else raw
    records: list[ImageRecord] = []

    for item in items:
        name = item.get("name") or item.get("image_id") or ""
        if not name:
            continue
        img_path = images_root / name
        attrs = item.get("attributes") or {}
        weather = str(attrs.get("weather", "undefined"))
        timeofday = str(attrs.get("timeofday", "undefined"))
        width, height = (
            _resolve_image_size(img_path, default_size) if inspect_image_size else default_size
        )

        boxes: list[list[float]] = []
        class_ids: list[int] = []
        occluded: list[bool] = []
        truncated: list[bool] = []

        ann_list = item.get("labels") if "labels" in item else item.get("objects", [])
        for ann in ann_list or []:
            box2d = ann.get("box2d")
            if not box2d:
                continue
            raw_cat = str(ann.get("category", "")).strip().lower()
            canonical = _BDD_SYNONYMS.get(raw_cat, raw_cat)
            if canonical not in class_to_id:
                continue
            x1 = float(box2d["x1"])
            y1 = float(box2d["y1"])
            x2 = float(box2d["x2"])
            y2 = float(box2d["y2"])
            if x2 <= x1 or y2 <= y1:
                continue
            ann_attrs = ann.get("attributes") or {}
            boxes.append([x1, y1, x2, y2])
            class_ids.append(class_to_id[canonical])
            occluded.append(bool(ann_attrs.get("occluded", False)))
            truncated.append(bool(ann_attrs.get("truncated", False)))

        records.append(
            ImageRecord(
                image_id=Path(name).name,
                path=str(img_path),
                width=int(width),
                height=int(height),
                dataset="bdd100k",
                weather=weather,
                timeofday=timeofday,
                boxes=boxes,
                class_ids=class_ids,
                occluded=occluded,
                truncated=truncated,
            )
        )
    return records
