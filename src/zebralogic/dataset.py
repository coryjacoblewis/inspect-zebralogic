"""Dataset loading and sample conversion for ZebraLogic (Grid Mode)."""

import json
from typing import Any, Literal

from inspect_ai.dataset import Dataset, Sample
from inspect_evals_utils.huggingface import hf_dataset

from zebralogic.prompts import format_zebralogic_prompt

DATASET_PATH = "WildEval/ZebraLogic"
DATASET_NAME = "grid_mode"
DATASET_SPLIT = "test"
DATASET_REVISION = "0a473f5a0054835754ed156d5a79c6ce27178bb1"

# Official size groupings from WildEval/ZeroEval (`src/evaluation/zebra_grid_eval.py`).
EASY_SIZES: frozenset[str] = frozenset({"2*2", "2*3", "2*4", "2*5", "2*6", "3*2", "3*3"})
HARD_SIZES: frozenset[str] = frozenset(
    {
        "3*4",
        "3*5",
        "4*2",
        "3*6",
        "4*3",
        "4*4",
        "5*2",
        "6*2",
        "4*5",
        "4*6",
        "5*3",
        "5*4",
        "5*5",
        "5*6",
        "6*3",
        "6*4",
        "6*5",
        "6*6",
    }
)

SMALL_SIZES: frozenset[str] = frozenset({"2*2", "2*3", "2*4", "2*5", "2*6", "3*2", "3*3", "4*2"})
MEDIUM_SIZES: frozenset[str] = frozenset({"3*4", "3*5", "3*6", "4*3", "4*4", "5*2", "6*2"})
LARGE_SIZES: frozenset[str] = frozenset({"4*5", "5*3", "4*6", "5*4", "6*3"})
XL_SIZES: frozenset[str] = frozenset({"5*5", "6*4", "5*6", "6*5", "6*6"})

ALL_SIZES: frozenset[str] = EASY_SIZES | HARD_SIZES

DifficultyFilter = Literal["easy", "hard"]
SizeBucketFilter = Literal["small", "medium", "large", "xl"]


def classify_difficulty(size: str) -> DifficultyFilter:
    """Map a grid size string (e.g. `"4*5"`) to its official difficulty tier.

    Args:
        size: Puzzle size string in `"{houses}*{features}"` format.

    Returns:
        `"easy"` or `"hard"`.

    Raises:
        ValueError: If `size` is not a recognized ZebraLogic grid size.
    """
    if size in EASY_SIZES:
        return "easy"
    if size in HARD_SIZES:
        return "hard"
    raise ValueError(f"Unknown ZebraLogic grid size: {size!r}")


def classify_size_bucket(size: str) -> SizeBucketFilter:
    """Map a grid size string to its official 4-tier complexity bucket.

    Args:
        size: Puzzle size string in `"{houses}*{features}"` format.

    Returns:
        One of `"small"`, `"medium"`, `"large"`, or `"xl"`.

    Raises:
        ValueError: If `size` is not a recognized ZebraLogic grid size.
    """
    if size in SMALL_SIZES:
        return "small"
    if size in MEDIUM_SIZES:
        return "medium"
    if size in LARGE_SIZES:
        return "large"
    if size in XL_SIZES:
        return "xl"
    raise ValueError(f"Unknown ZebraLogic grid size: {size!r}")


def solution_to_table(solution: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Convert a Hugging Face ZebraLogic `solution` struct into a nested table dict.

    Args:
        solution: Mapping containing `"header"` (list of column names starting with
            `"House"`) and `"rows"` (list of row value lists).

    Returns:
        Nested mapping of `{"House 1": {feature: value, ...}, ...}`.

    Raises:
        ValueError: If `solution["header"]` does not start with `"House"` or row
            lengths do not match the header.
    """
    columns: list[str] = solution["header"]
    rows: list[list[str]] = solution["rows"]
    if not columns or columns[0] != "House":
        raise ValueError(f"Expected first column to be 'House', got {columns!r}")

    table: dict[str, dict[str, str]] = {}
    for i, row in enumerate(rows):
        if len(row) != len(columns):
            raise ValueError(
                f"Row {i} length ({len(row)}) does not match header length ({len(columns)})"
            )
        table[f"House {i + 1}"] = {columns[j]: row[j] for j in range(1, len(columns))}
    return table


def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert one `WildEval/ZebraLogic` (`grid_mode`) record into an Inspect `Sample`.

    Args:
        record: Raw dataset record with `id`, `size`, `puzzle`, and `solution`.

    Returns:
        Inspect `Sample` with formatted prompt input, canonical JSON target,
        and grid metadata for grouped metrics.
    """
    solution = record["solution"]
    header: list[str] = solution["header"]
    num_houses = len(solution["rows"])
    num_features = len(header) - 1
    size: str = record["size"]
    solution_table = solution_to_table(solution)

    return Sample(
        id=str(record["id"]),
        input=format_zebralogic_prompt(
            puzzle=record["puzzle"],
            header=header,
            num_houses=num_houses,
        ),
        target=json.dumps(solution_table, sort_keys=True),
        metadata={
            "size": size,
            "num_houses": num_houses,
            "num_features": num_features,
            "difficulty": classify_difficulty(size),
            "size_bucket": classify_size_bucket(size),
            "solution_table": solution_table,
        },
    )


def _normalize_sizes_filter(sizes: list[str] | str | None) -> set[str] | None:
    if sizes is None:
        return None
    if isinstance(sizes, str):
        raw_items = [s.strip() for s in sizes.split(",") if s.strip()]
    else:
        raw_items = [s.strip() for s in sizes if s.strip()]
    normalized = {s.replace("x", "*").replace("X", "*") for s in raw_items}
    unknown = normalized - ALL_SIZES
    if unknown:
        raise ValueError(
            f"Invalid ZebraLogic grid size(s): {sorted(unknown)}. "
            f"Valid sizes are 2*2 through 6*6 (e.g. '3*4' or '3x4')."
        )
    return normalized


def load_zebralogic_dataset(
    difficulty: DifficultyFilter | None = None,
    size_bucket: SizeBucketFilter | None = None,
    sizes: list[str] | str | None = None,
    shuffle: bool = False,
    seed: int = 42,
) -> Dataset:
    """Load the pinned `WildEval/ZebraLogic` (`grid_mode`) dataset.

    Args:
        difficulty: Optional filter for `"easy"` (280 puzzles) or `"hard"` (720 puzzles).
        size_bucket: Optional filter for `"small"`, `"medium"`, `"large"`, or `"xl"`.
        sizes: Optional specific grid size(s) (e.g. `["2*2", "3*3"]` or `"5*6,6*6"`).
            Accepts either `"*"` or `"x"` as the separator.
        shuffle: Whether to shuffle dataset order.
        seed: Random seed used when `shuffle=True`.

    Returns:
        Inspect `Dataset` of ZebraLogic grid puzzles.

    Raises:
        ValueError: If any filter argument is invalid.
    """
    if difficulty is not None and difficulty not in ("easy", "hard"):
        raise ValueError(f"Invalid difficulty {difficulty!r}; expected 'easy' or 'hard'.")
    if size_bucket is not None and size_bucket not in ("small", "medium", "large", "xl"):
        raise ValueError(
            f"Invalid size_bucket {size_bucket!r}; expected 'small', 'medium', 'large', or 'xl'."
        )
    allowed_sizes = _normalize_sizes_filter(sizes)

    dataset = hf_dataset(
        path=DATASET_PATH,
        name=DATASET_NAME,
        split=DATASET_SPLIT,
        revision=DATASET_REVISION,
        sample_fields=record_to_sample,
        shuffle=shuffle,
        seed=seed,
    )

    if difficulty is not None:
        dataset = dataset.filter(
            lambda sample: (
                sample.metadata is not None and sample.metadata.get("difficulty") == difficulty
            )
        )
    if size_bucket is not None:
        dataset = dataset.filter(
            lambda sample: (
                sample.metadata is not None and sample.metadata.get("size_bucket") == size_bucket
            )
        )
    if allowed_sizes is not None:
        dataset = dataset.filter(
            lambda sample: (
                sample.metadata is not None and sample.metadata.get("size") in allowed_sizes
            )
        )

    return dataset
