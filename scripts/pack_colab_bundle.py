"""Pack a lean Colab L4 dataset bundle containing only exact split images + DAWN.

Creates a zip archive with:
  - bdd100k/train/annotations/bdd100k_labels_images_train.json (2,000 cal_clean items)
  - bdd100k/train/images/<name>.jpg (2,000 images)
  - bdd100k/val/annotations/bdd100k_labels_images_val.json (6,647 test items)
  - bdd100k/val/images/<name>.jpg (6,647 images)
  - dawn/... (all DAWN images + VOC XML / YOLO TXT labels)
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.bdd100k import parse_bdd100k_labels, resolve_bdd_paths
from src.data.schema import load_prompt_config
from src.data.splits import build_bdd_splits

_UNCOMPRESSED_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pack lean BDD100K+DAWN bundle for Colab L4.")
    parser.add_argument("--data-root", type=str, default="D:/ai-data")
    parser.add_argument("--out", type=str, default="D:/ai-data/cautious_ovd_colab_bundle.zip")
    parser.add_argument("--prompt-config", type=str, default="configs/prompts.json")
    parser.add_argument("--cal-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _filter_raw_bdd_json(raw_json_path: Path, keep_names: set[str]) -> tuple[str, int]:
    with open(raw_json_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)

    def _keep(item: dict) -> bool:
        name = item.get("name") or item.get("image_id") or ""
        return Path(name).name in keep_names

    if isinstance(raw, dict) and "frames" in raw:
        filtered_frames = [item for item in raw["frames"] if _keep(item)]
        payload = dict(raw)
        payload["frames"] = filtered_frames
        count = len(filtered_frames)
    elif isinstance(raw, list):
        payload = [item for item in raw if _keep(item)]
        count = len(payload)
    else:
        raise ValueError(f"Unsupported BDD100K JSON format in {raw_json_path}")

    return json.dumps(payload), count


def _verify_bundle(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        for split in ("train", "val"):
            ann_arc = f"bdd100k/{split}/annotations/bdd100k_labels_images_{split}.json"
            assert ann_arc in names, f"Missing {ann_arc} in zip"
            raw = json.loads(zf.read(ann_arc).decode("utf-8"))
            items = raw["frames"] if isinstance(raw, dict) and "frames" in raw else raw
            for item in items:
                img_name = Path(item.get("name") or item.get("image_id")).name
                img_arc = f"bdd100k/{split}/images/{img_name}"
                assert img_arc in names, f"Missing image {img_arc} referenced in {ann_arc}"
        dawn_imgs = [n for n in names if n.startswith("dawn/") and n.lower().endswith(".jpg")]
        assert len(dawn_imgs) > 0, "No DAWN images found in bundle"
    size_mb = zip_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Verified bundle {zip_path}: {len(names)} entries, {size_mb:.1f} MB")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    bdd_root = data_root / "bdd100k"
    dawn_root = data_root / "dawn"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = load_prompt_config(args.prompt_config)
    c2i = cfg["class_to_id"]

    train_json, train_img_dir = resolve_bdd_paths(bdd_root, "train")
    val_json, val_img_dir = resolve_bdd_paths(bdd_root, "val")
    if not train_json or not val_json or not train_img_dir or not val_img_dir:
        raise FileNotFoundError(f"Missing BDD100K train/val under {bdd_root}")
    if not dawn_root.exists():
        raise FileNotFoundError(f"Missing DAWN directory under {dawn_root}")

    train_recs = parse_bdd100k_labels(train_json, train_img_dir, c2i)
    val_recs = parse_bdd100k_labels(val_json, val_img_dir, c2i)
    splits = build_bdd_splits(train_recs, val_recs, cal_size=args.cal_size, seed=args.seed)

    train_keep = {rec.image_id: Path(rec.path) for rec in splits["cal_clean"]}
    val_keep: dict[str, Path] = {}
    for split_name in (
        "test_id_clear_day",
        "test_shift_night",
        "test_shift_rain",
        "test_shift_fog_snow",
    ):
        for rec in splits[split_name]:
            val_keep[rec.image_id] = Path(rec.path)

    pruned_train_str, n_train = _filter_raw_bdd_json(train_json, set(train_keep.keys()))
    pruned_val_str, n_val = _filter_raw_bdd_json(val_json, set(val_keep.keys()))
    print(f"Pruned JSONs: train={n_train} cal_clean, val={n_val} test split images")

    with zipfile.ZipFile(out_path, "w") as zf:
        zf.writestr(
            "bdd100k/train/annotations/bdd100k_labels_images_train.json",
            pruned_train_str,
            compress_type=zipfile.ZIP_DEFLATED,
        )
        zf.writestr(
            "bdd100k/val/annotations/bdd100k_labels_images_val.json",
            pruned_val_str,
            compress_type=zipfile.ZIP_DEFLATED,
        )

        for img_name, img_path in sorted(train_keep.items()):
            zf.write(img_path, f"bdd100k/train/images/{img_name}", compress_type=zipfile.ZIP_STORED)
        for img_name, img_path in sorted(val_keep.items()):
            zf.write(img_path, f"bdd100k/val/images/{img_name}", compress_type=zipfile.ZIP_STORED)

        dawn_count = 0
        for file_path in sorted(dawn_root.rglob("*")):
            if not file_path.is_file():
                continue
            if ".git" in file_path.parts:
                continue
            rel = file_path.relative_to(dawn_root).as_posix()
            ctype = (
                zipfile.ZIP_STORED
                if file_path.suffix.lower() in _UNCOMPRESSED_EXTS
                else zipfile.ZIP_DEFLATED
            )
            zf.write(file_path, f"dawn/{rel}", compress_type=ctype)
            dawn_count += 1
        print(f"Added {dawn_count} DAWN files")

    _verify_bundle(out_path)


if __name__ == "__main__":
    main()
