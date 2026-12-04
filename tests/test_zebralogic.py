import json
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from pytest_inspect_evals.assertions import assert_eval_success, assert_task_structure
from pytest_inspect_evals.solvers import mock_solver_with_output

from zebralogic import zebralogic
from zebralogic.dataset import (
    ALL_SIZES,
    EASY_SIZES,
    HARD_SIZES,
    LARGE_SIZES,
    MEDIUM_SIZES,
    SMALL_SIZES,
    XL_SIZES,
    _normalize_sizes_filter,
    classify_difficulty,
    classify_size_bucket,
    load_zebralogic_dataset,
    record_to_sample,
    solution_to_table,
)
from zebralogic.zebralogic import EVAL_VERSION

EASY_RECORD: dict[str, Any] = {
    "id": "lgp-test-2x2-0",
    "size": "2*2",
    "puzzle": "There are 2 houses. 1. Alice lives in House 1. 2. Alice drinks tea.",
    "solution": {
        "header": ["House", "Name", "Drink"],
        "rows": [
            ["1", "Alice", "tea"],
            ["2", "Bob", "water"],
        ],
    },
}

HARD_RECORD: dict[str, Any] = {
    "id": "lgp-test-5x5-0",
    "size": "5*5",
    "puzzle": "There are 5 houses with 5 attributes.",
    "solution": {
        "header": ["House", "Name", "Color", "Drink", "Pet", "Food"],
        "rows": [
            ["1", "Alice", "red", "tea", "cat", "pasta"],
            ["2", "Bob", "blue", "water", "dog", "pizza"],
            ["3", "Carol", "green", "milk", "bird", "salad"],
            ["4", "Dave", "yellow", "coffee", "fish", "soup"],
            ["5", "Eric", "white", "juice", "horse", "steak"],
        ],
    },
}


def test_version_comes_from_eval_yaml() -> None:
    assert EVAL_VERSION == "1-A"


def test_size_partitions_cover_all_25_grids() -> None:
    assert len(ALL_SIZES) == 25
    assert EASY_SIZES.isdisjoint(HARD_SIZES)
    assert EASY_SIZES | HARD_SIZES == ALL_SIZES
    assert len(EASY_SIZES) == 7
    assert len(HARD_SIZES) == 18

    buckets = [SMALL_SIZES, MEDIUM_SIZES, LARGE_SIZES, XL_SIZES]
    assert set().union(*buckets) == ALL_SIZES
    assert sum(len(b) for b in buckets) == 25

    for size in EASY_SIZES:
        assert classify_difficulty(size) == "easy"
    for size in HARD_SIZES:
        assert classify_difficulty(size) == "hard"
    for size in SMALL_SIZES:
        assert classify_size_bucket(size) == "small"
    for size in MEDIUM_SIZES:
        assert classify_size_bucket(size) == "medium"
    for size in LARGE_SIZES:
        assert classify_size_bucket(size) == "large"
    for size in XL_SIZES:
        assert classify_size_bucket(size) == "xl"


def test_invalid_size_raises() -> None:
    with pytest.raises(ValueError, match="Unknown ZebraLogic grid size"):
        classify_difficulty("7*7")
    with pytest.raises(ValueError, match="Unknown ZebraLogic grid size"):
        classify_size_bucket("1*1")
    with pytest.raises(ValueError, match="Invalid ZebraLogic grid size"):
        _normalize_sizes_filter("2*2,9*9")


def test_normalize_sizes_filter_accepts_x_and_star() -> None:
    assert _normalize_sizes_filter("2x2, 3*4") == {"2*2", "3*4"}
    assert _normalize_sizes_filter(["5X6"]) == {"5*6"}
    assert _normalize_sizes_filter(None) is None


def test_solution_to_table_validation_errors() -> None:
    with pytest.raises(ValueError, match="House"):
        solution_to_table({"header": ["Person", "Drink"], "rows": [["1", "tea"]]})
    with pytest.raises(ValueError, match="does not match header length"):
        solution_to_table({"header": ["House", "Name", "Drink"], "rows": [["1", "Alice"]]})


def test_load_zebralogic_dataset_filters_and_validation() -> None:
    base = MemoryDataset([record_to_sample(EASY_RECORD), record_to_sample(HARD_RECORD)])

    with patch("zebralogic.dataset.hf_dataset", return_value=base):
        easy_ds = load_zebralogic_dataset(difficulty="easy")
        assert [s.id for s in easy_ds] == ["lgp-test-2x2-0"]

        xl_ds = load_zebralogic_dataset(size_bucket="xl")
        assert [s.id for s in xl_ds] == ["lgp-test-5x5-0"]

        size_ds = load_zebralogic_dataset(sizes="5x5")
        assert [s.id for s in size_ds] == ["lgp-test-5x5-0"]

    with pytest.raises(ValueError, match="Invalid difficulty"):
        load_zebralogic_dataset(difficulty=cast(Any, "medium"))

    with pytest.raises(ValueError, match="Invalid size_bucket"):
        load_zebralogic_dataset(size_bucket=cast(Any, "tiny"))


def test_scorer_falls_back_to_target_json_without_metadata_table(tmp_path: Path) -> None:
    easy = record_to_sample(EASY_RECORD)
    assert easy.metadata is not None
    metadata_without_table = {k: v for k, v in easy.metadata.items() if k != "solution_table"}
    stripped_sample = Sample(
        id=easy.id,
        input=easy.input,
        target=easy.target,
        metadata=metadata_without_table,
    )
    perfect_json = json.dumps(
        {
            "reasoning": "Solved from target fallback.",
            "solution": {
                "House 1": {"Name": "Alice", "Drink": "tea"},
                "House 2": {"Name": "Bob", "Drink": "water"},
            },
        }
    )
    with patch(
        "zebralogic.zebralogic.load_zebralogic_dataset",
        return_value=MemoryDataset([stripped_sample]),
    ):
        task = zebralogic(solver=mock_solver_with_output(perfect_json))
        [log] = inspect_eval(tasks=task, model="mockllm/model", log_dir=str(tmp_path))

    assert_eval_success(log, expected_sample_count=1)
    assert log.results is not None
    assert log.results.scores is not None
    by_name = {s.name: s.metrics for s in log.results.scores}
    assert by_name["puzzle_accuracy"]["mean"].value == pytest.approx(1.0)
    assert by_name["zebralogic_scorer"]["micro_cell_accuracy"].value == pytest.approx(1.0)


def test_end_to_end_grouped_and_micro_metrics(tmp_path: Path) -> None:
    easy_sample = record_to_sample(EASY_RECORD)
    hard_sample = record_to_sample(HARD_RECORD)
    # Solves the 2x2 easy puzzle (4/4 = 1.0) and matches 4/25 = 0.16 cells on the 5x5 hard puzzle
    # (House 1 Alice/tea + House 2 Bob/water):
    # puzzle_accuracy mean = 0.5, easy = 1.0, hard = 0.0, small = 1.0, xl = 0.0
    # macro cell_accuracy = (1.0 + 0.16) / 2 = 0.58, micro_cell_accuracy = (4 + 4) / (4 + 25) = 8 / 29
    easy_solution_json = json.dumps(
        {
            "reasoning": "Only matches the 2x2 puzzle.",
            "solution": {
                "House 1": {"Name": "Alice", "Drink": "tea"},
                "House 2": {"Name": "Bob", "Drink": "water"},
            },
        }
    )
    mock_dataset = MemoryDataset([easy_sample, hard_sample])
    with patch("zebralogic.zebralogic.load_zebralogic_dataset", return_value=mock_dataset):
        task = zebralogic(solver=mock_solver_with_output(easy_solution_json))
        [log] = inspect_eval(tasks=task, model="mockllm/model", log_dir=str(tmp_path))

    assert_eval_success(log, expected_sample_count=2)
    assert log.results is not None
    assert log.results.scores is not None
    by_name = {s.name: s.metrics for s in log.results.scores}
    pa = by_name["puzzle_accuracy"]
    assert pa["mean"].value == pytest.approx(0.5)
    assert pa["grouped_easy_puzzle_accuracy"].value == pytest.approx(1.0)
    assert pa["grouped_hard_puzzle_accuracy"].value == pytest.approx(0.0)
    assert pa["grouped_small_puzzle_accuracy"].value == pytest.approx(1.0)
    assert pa["grouped_xl_puzzle_accuracy"].value == pytest.approx(0.0)
    assert by_name["cell_accuracy"]["mean"].value == pytest.approx(0.58)
    assert by_name["zebralogic_scorer"]["micro_cell_accuracy"].value == pytest.approx(8.0 / 29.0)


def test_record_to_sample() -> None:
    sample = record_to_sample(EASY_RECORD)
    assert sample.id == "lgp-test-2x2-0"
    assert isinstance(sample.input, str)
    assert EASY_RECORD["puzzle"] in sample.input
    assert sample.metadata is not None
    assert sample.metadata["size"] == "2*2"
    assert sample.metadata["num_houses"] == 2
    assert sample.metadata["num_features"] == 2
    assert sample.metadata["difficulty"] == "easy"
    assert sample.metadata["size_bucket"] == "small"
    assert json.loads(str(sample.target)) == {
        "House 1": {"Name": "Alice", "Drink": "tea"},
        "House 2": {"Name": "Bob", "Drink": "water"},
    }


def test_task_structure_and_mock_model_e2e(tmp_path: Path) -> None:
    mock_dataset = MemoryDataset([record_to_sample(EASY_RECORD), record_to_sample(HARD_RECORD)])
    with patch("zebralogic.zebralogic.load_zebralogic_dataset", return_value=mock_dataset):
        task = zebralogic()
        assert_task_structure(task)
        [log] = inspect_eval(tasks=task, model="mockllm/model", log_dir=str(tmp_path))

    assert_eval_success(log, expected_sample_count=2)
    assert log.results is not None
    assert log.results.scores is not None
    score_names = {s.name for s in log.results.scores}
    assert {"puzzle_accuracy", "cell_accuracy", "no_answer", "zebralogic_scorer"} <= score_names


def test_end_to_end_exact_scoring_metrics(tmp_path: Path) -> None:
    easy_sample = record_to_sample(EASY_RECORD)
    perfect_json = json.dumps(
        {
            "reasoning": "Alice in 1 with tea, Bob in 2 with water.",
            "solution": {
                "House 1": {"Name": "Alice", "Drink": "tea"},
                "House 2": {"Name": "Bob", "Drink": "water"},
            },
        }
    )
    mock_dataset = MemoryDataset([easy_sample])
    with patch("zebralogic.zebralogic.load_zebralogic_dataset", return_value=mock_dataset):
        task = zebralogic(solver=mock_solver_with_output(perfect_json))
        [log] = inspect_eval(tasks=task, model="mockllm/model", log_dir=str(tmp_path))

    assert_eval_success(log, expected_sample_count=1)
    assert log.results is not None
    assert log.results.scores is not None
    by_name = {s.name: s.metrics for s in log.results.scores}
    assert by_name["puzzle_accuracy"]["mean"].value == pytest.approx(1.0)
    assert by_name["cell_accuracy"]["mean"].value == pytest.approx(1.0)
    assert by_name["no_answer"]["mean"].value == pytest.approx(0.0)
    assert by_name["zebralogic_scorer"]["micro_cell_accuracy"].value == pytest.approx(1.0)


@pytest.mark.dataset_download
def test_dataset_download_full_pinned_split() -> None:
    dataset = load_zebralogic_dataset()
    assert len(dataset) == 1000
    assert len({sample.id for sample in dataset}) == 1000
