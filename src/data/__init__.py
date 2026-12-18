"""Dataset parsers, schema definitions, and leak-free splitting utilities."""

from src.data.bdd100k import parse_bdd100k_labels
from src.data.dawn import parse_dawn_dataset
from src.data.schema import ImageRecord, load_prompt_config
from src.data.splits import assert_disjoint_splits, build_bdd_splits, scene_key

__all__ = [
    "ImageRecord",
    "assert_disjoint_splits",
    "build_bdd_splits",
    "load_prompt_config",
    "parse_bdd100k_labels",
    "parse_dawn_dataset",
    "scene_key",
]
