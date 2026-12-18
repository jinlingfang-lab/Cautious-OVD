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
