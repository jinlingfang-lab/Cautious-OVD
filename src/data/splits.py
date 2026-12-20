"""Leak-free dataset splitting and scene-disjointness verification."""

import random
from pathlib import Path

from src.data.schema import ImageRecord


def scene_key(image_id: str) -> str:
    """Extract scene prefix so frames from the same sequence never leak across splits."""
    return Path(image_id).stem.split("-")[0]


def assert_disjoint_splits(splits: dict[str, list[ImageRecord]]) -> None:
    """Verify zero image_id overlap across all splits and zero scene overlap cal vs test."""
    seen_ids: dict[str, str] = {}
    for split_name, records in splits.items():
        for rec in records:
            if rec.image_id in seen_ids:
                raise AssertionError(
                    f"Image leakage: {rec.image_id} appears in both "
                    f"'{seen_ids[rec.image_id]}' and '{split_name}'"
                )
            seen_ids[rec.image_id] = split_name

    cal_scenes = {scene_key(rec.image_id) for rec in splits.get("cal_clean", [])}
    if not cal_scenes:
        return
    for split_name, records in splits.items():
        if not split_name.startswith("test_"):
            continue
        overlap = cal_scenes.intersection(scene_key(rec.image_id) for rec in records)
        if overlap:
            sample = next(iter(overlap))
            raise AssertionError(
                f"Scene leakage between 'cal_clean' and '{split_name}' (scene_key={sample})"
            )


def build_bdd_splits(
    train_records: list[ImageRecord],
    val_records: list[ImageRecord],
    cal_size: int = 2000,
    seed: int = 42,
) -> dict[str, list[ImageRecord]]:
    """Build clean calibration split from train and ID/shift evaluation splits from val."""
    clean_candidates = [
        rec
        for rec in train_records
        if rec.weather.lower() == "clear" and rec.timeofday.lower() == "daytime"
    ]
    rng = random.Random(seed)
    sorted_candidates = sorted(clean_candidates, key=lambda r: r.image_id)
    if len(sorted_candidates) <= cal_size:
        cal_clean = sorted_candidates
    else:
        cal_clean = rng.sample(sorted_candidates, cal_size)

    test_id_clear_day: list[ImageRecord] = []
    test_shift_night: list[ImageRecord] = []
    test_shift_rain: list[ImageRecord] = []
    test_shift_fog_snow: list[ImageRecord] = []

    for rec in val_records:
        weather = rec.weather.lower()
        tod = rec.timeofday.lower()
        if tod == "night":
            test_shift_night.append(rec)
        elif weather == "rainy":
            test_shift_rain.append(rec)
        elif weather in ("foggy", "snowy"):
            test_shift_fog_snow.append(rec)
        elif weather == "clear" and tod == "daytime":
            test_id_clear_day.append(rec)

    splits = {
        "cal_clean": cal_clean,
        "test_id_clear_day": test_id_clear_day,
        "test_shift_night": test_shift_night,
        "test_shift_rain": test_shift_rain,
        "test_shift_fog_snow": test_shift_fog_snow,
    }
    assert_disjoint_splits(splits)
    return splits


def split_calibration_rows(
    rows: list[dict], fit_fraction: float = 0.5, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    """Split calibration rows into disjoint cal_fit (calibrators) and cal_crc (CRC).

    Groups by scene_key so frames from the same sequence stay in one partition.
    If all rows share a single scene key (e.g., synthetic smoke tests), falls back
    to an image-level disjoint split.
    """
    if len(rows) < 2:
        raise ValueError("Need at least 2 calibration rows to split cal_fit and cal_crc.")

    by_scene: dict[str, list[dict]] = {}
    for row in rows:
        key = scene_key(str(row["image_id"]))
        by_scene.setdefault(key, []).append(row)

    rng = random.Random(seed)
    target_fit = max(1, min(len(rows) - 1, int(round(len(rows) * fit_fraction))))

    if len(by_scene) >= 2:
        scene_keys = sorted(by_scene.keys())
        rng.shuffle(scene_keys)
        cal_fit: list[dict] = []
        cal_crc: list[dict] = []
        for idx, sk in enumerate(scene_keys):
            group = by_scene[sk]
            if len(cal_fit) < target_fit and (idx < len(scene_keys) - 1 or len(cal_crc) > 0):
                cal_fit.extend(group)
            else:
                cal_crc.extend(group)
        if not cal_crc:
            last_sk = scene_keys[-1]
            moved = by_scene[last_sk]
            cal_fit = cal_fit[: -len(moved)]
            cal_crc = moved
        fit_scenes = {scene_key(str(r["image_id"])) for r in cal_fit}
        crc_scenes = {scene_key(str(r["image_id"])) for r in cal_crc}
        assert fit_scenes.isdisjoint(crc_scenes), "Scene leakage between cal_fit and cal_crc."
    else:
        ordered = sorted(rows, key=lambda r: str(r["image_id"]))
        rng.shuffle(ordered)
        cal_fit = ordered[:target_fit]
        cal_crc = ordered[target_fit:]

    fit_ids = {str(r["image_id"]) for r in cal_fit}
    crc_ids = {str(r["image_id"]) for r in cal_crc}
    assert fit_ids.isdisjoint(crc_ids), "Image leakage between cal_fit and cal_crc."
    return cal_fit, cal_crc
