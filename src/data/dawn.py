"""DAWN adverse-weather dataset parser supporting Pascal VOC XML and YOLO TXT labels."""

import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from src.data.schema import ImageRecord

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

_DAWN_VOC_SYNONYMS = {
    "person": "pedestrian",
    "pedestrian": "pedestrian",
    "rider": "rider",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "motor": "motorcycle",
    "bus": "bus",
    "truck": "truck",
}

# Fallback COCO class-index mapping used only when Pascal VOC XML labels are absent.
_DAWN_YOLO_ID_TO_NAME = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def _parse_voc_xml(
    xml_path: Path, class_to_id: dict[str, int]
) -> tuple[list[list[float]], list[int]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes: list[list[float]] = []
    class_ids: list[int] = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        bbox_el = obj.find("bndbox")
        if name_el is None or bbox_el is None or not name_el.text:
            continue
        canonical = _DAWN_VOC_SYNONYMS.get(name_el.text.strip().lower())
        if not canonical or canonical not in class_to_id:
            continue
        xmin = float(bbox_el.findtext("xmin", "0"))
        ymin = float(bbox_el.findtext("ymin", "0"))
        xmax = float(bbox_el.findtext("xmax", "0"))
        ymax = float(bbox_el.findtext("ymax", "0"))
        if xmax <= xmin or ymax <= ymin:
            continue
        boxes.append([xmin, ymin, xmax, ymax])
        class_ids.append(class_to_id[canonical])
    return boxes, class_ids


def _parse_yolo_txt(
    txt_path: Path, width: int, height: int, class_to_id: dict[str, int]
) -> tuple[list[list[float]], list[int]]:
    boxes: list[list[float]] = []
    class_ids: list[int] = []
    with open(txt_path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            raw_cls = int(float(parts[0]))
            raw_name = _DAWN_YOLO_ID_TO_NAME.get(raw_cls)
            if not raw_name:
                continue
            canonical = _DAWN_VOC_SYNONYMS.get(raw_name)
            if not canonical or canonical not in class_to_id:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = max(0.0, (cx - bw / 2.0) * width)
            y1 = max(0.0, (cy - bh / 2.0) * height)
            x2 = min(float(width), (cx + bw / 2.0) * width)
            y2 = min(float(height), (cy + bh / 2.0) * height)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            class_ids.append(class_to_id[canonical])
    return boxes, class_ids


def _infer_weather(img_path: Path) -> str:
    lower_parts = [p.lower() for p in img_path.parts]
    for candidate in ("fog", "rain", "snow", "sand"):
        if any(candidate in p for p in lower_parts):
            return candidate
    return "adverse"


def parse_dawn_dataset(
    dawn_root: str | Path,
    class_to_id: dict[str, int],
) -> list[ImageRecord]:
    """Scan DAWN root directory for images and matching VOC XML or YOLO TXT labels."""
    root = Path(dawn_root)
    if not root.exists():
        return []

    records: list[ImageRecord] = []
    image_paths = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )

    for img_path in image_paths:
        with Image.open(img_path) as im:
            width, height = im.size

        xml_candidates = [
            img_path.with_suffix(".xml"),
            img_path.parent / "Annotations" / f"{img_path.stem}.xml",
            img_path.parent.parent / "Annotations" / f"{img_path.stem}.xml",
        ]
        txt_candidates = [
            img_path.with_suffix(".txt"),
            img_path.parent / "labels" / f"{img_path.stem}.txt",
            img_path.parent.parent / "labels" / f"{img_path.stem}.txt",
        ]
        for sibling in sorted(img_path.parent.iterdir()):
            if sibling.is_dir():
                lname = sibling.name.lower()
                if "pascal_voc" in lname or lname == "xml":
                    xml_candidates.append(sibling / f"{img_path.stem}.xml")
                elif "yolo" in lname:
                    txt_candidates.append(sibling / f"{img_path.stem}.txt")

        boxes: list[list[float]] = []
        class_ids: list[int] = []
        xml_path = next((p for p in xml_candidates if p.exists()), None)
        if xml_path is not None:
            boxes, class_ids = _parse_voc_xml(xml_path, class_to_id)
        else:
            txt_path = next((p for p in txt_candidates if p.exists()), None)
            if txt_path is not None:
                boxes, class_ids = _parse_yolo_txt(txt_path, width, height, class_to_id)

        weather = _infer_weather(img_path)
        rel_id = str(img_path.relative_to(root)).replace("\\", "/")
        records.append(
            ImageRecord(
                image_id=rel_id,
                path=str(img_path),
                width=int(width),
                height=int(height),
                dataset="dawn",
                weather=weather,
                timeofday="daytime",  # DAWN has weather tags only; placeholder for schema compatibility
                boxes=boxes,
                class_ids=class_ids,
                occluded=[False] * len(boxes),
                truncated=[False] * len(boxes),
            )
        )
    return records
