"""Unified image/annotation schema and prompt configuration loader."""

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ImageRecord:
    """Normalized detection sample across BDD100K, DAWN, and synthetic datasets."""

    image_id: str
    path: str
    width: int
    height: int
    dataset: str
    weather: str
    timeofday: str
    boxes: list[list[float]] = field(default_factory=list)
    class_ids: list[int] = field(default_factory=list)
    occluded: list[bool] = field(default_factory=list)
    truncated: list[bool] = field(default_factory=list)


def load_prompt_config(path: str | Path = "configs/prompts.json") -> dict:
    """Load canonical classes, prompt templates, and dataset label mappings."""
    with open(path, "r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    cfg["class_to_id"] = {name: idx for idx, name in enumerate(cfg["classes"])}
    return cfg
