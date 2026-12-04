import json
import math
from typing import cast

import pytest

from zebralogic.scoring import (
    extract_solution_payload,
    normalize_cell_value,
    score_grid_prediction,
)

SAMPLE_SOLUTION: dict[str, dict[str, str]] = {
    "House 1": {"Name": "Arnold", "Drink": "tea"},
    "House 2": {"Name": "Peter", "Drink": "water"},
}


def test_exact_bare_json_match() -> None:
    completion = json.dumps(
        {
            "reasoning": "Clue 1 places Arnold in House 1.",
            "solution": SAMPLE_SOLUTION,
        }
    )
    res = score_grid_prediction(completion, SAMPLE_SOLUTION)
    assert res.parsed is True
    assert res.solved is True
    assert res.correct_cells == 4
    assert res.total_cells == 4
    assert res.cell_accuracy == pytest.approx(1.0)


def test_fenced_json_with_surrounding_prose() -> None:
    completion = (
        "Let's work through each clue carefully.\n"
        "```json\n"
        + json.dumps({"reasoning": "Step by step.", "solution": SAMPLE_SOLUTION}, indent=2)
        + "\n```\nHope that helps!"
    )
    res = score_grid_prediction(completion, SAMPLE_SOLUTION)
    assert res.parsed is True
    assert res.solved is True
    assert res.correct_cells == 4


def test_picks_last_complete_solution_json() -> None:
    wrong_draft = json.dumps(
        {
            "reasoning": "First draft (wrong).",
            "solution": {
                "House 1": {"Name": "Peter", "Drink": "water"},
                "House 2": {"Name": "Arnold", "Drink": "tea"},
            },
        }
    )
    final_answer = json.dumps(
        {
            "reasoning": "Wait, swapping houses fixes Clue 2.",
            "solution": SAMPLE_SOLUTION,
        }
    )
    completion = f"Draft:\n{wrong_draft}\n\nCorrected final answer:\n{final_answer}"
    res = score_grid_prediction(completion, SAMPLE_SOLUTION)
    assert res.parsed is True
    assert res.solved is True
    assert res.correct_cells == 4


def test_braces_inside_reasoning_string() -> None:
    completion = json.dumps(
        {
            "reasoning": 'The candidate set is {"Arnold", "Peter"} -> {1: Arnold}.',
            "solution": SAMPLE_SOLUTION,
        }
    )
    res = score_grid_prediction(completion, SAMPLE_SOLUTION)
    assert res.parsed is True
    assert res.solved is True


def test_stray_quote_and_unclosed_brace_in_prose_before_json() -> None:
    payload = json.dumps({"reasoning": "Solved.", "solution": SAMPLE_SOLUTION})
    completion = f'Note: the board is 6" wide and set {{unclosed.\n{payload}'
    res = score_grid_prediction(completion, SAMPLE_SOLUTION)
    assert res.parsed is True
    assert res.solved is True


def test_unescaped_quotes_inside_reasoning_still_extracts_solution() -> None:
    completion = (
        "```json\n"
        "{\n"
        '  "reasoning": "Clue 1 says "Arnold" is in House 1, so "Peter" is in House 2.",\n'
        '  "solution": {\n'
        '    "House 1": {"Name": "Arnold", "Drink": "tea"},\n'
        '    "House 2": {"Name": "Peter", "Drink": "water"}\n'
        "  }\n"
        "}\n"
        "```"
    )
    res = score_grid_prediction(completion, SAMPLE_SOLUTION)
    assert res.parsed is True
    assert res.solved is True
    assert res.correct_cells == 4


def test_draft_valid_json_followed_by_broken_reasoning_final_solution_picks_latest() -> None:
    wrong_draft = json.dumps(
        {
            "reasoning": "First draft (wrong).",
            "solution": {
                "House 1": {"Name": "Peter", "Drink": "water"},
                "House 2": {"Name": "Arnold", "Drink": "tea"},
            },
        }
    )
    final_broken_reasoning = (
        "{\n"
        '  "reasoning": "Wait, "Arnold" must be in House 1!",\n'
        '  "solution": {\n'
        '    "House 1": {"Name": "Arnold", "Drink": "tea"},\n'
        '    "House 2": {"Name": "Peter", "Drink": "water"}\n'
        "  }\n"
        "}"
    )
    completion = f"Draft:\n{wrong_draft}\n\nFinal:\n{final_broken_reasoning}"
    res = score_grid_prediction(completion, SAMPLE_SOLUTION)
    assert res.parsed is True
    assert res.solved is True
    assert res.correct_cells == 4


def test_raw_newlines_inside_reasoning_tolerated() -> None:
    completion = (
        "{\n"
        '  "reasoning": "Line 1\nLine 2",\n'
        '  "solution": {\n'
        '    "House 1": {"Name": "Arnold", "Drink": "tea"},\n'
        '    "House 2": {"Name": "Peter", "Drink": "water"}\n'
        "  }\n"
        "}"
    )
    res = score_grid_prediction(completion, SAMPLE_SOLUTION)
    assert res.parsed is True
    assert res.solved is True


def test_case_whitespace_and_list_normalization() -> None:
    completion = json.dumps(
        {
            "reasoning": "ok",
            "solution": {
                "House 1": {"Name": "  ARNOLD ", "Drink": ["TEA"]},
                "House 2": {"Name": "peter", "Drink": " Water\t"},
            },
        }
    )
    res = score_grid_prediction(completion, SAMPLE_SOLUTION)
    assert res.parsed is True
    assert res.solved is True
    assert res.correct_cells == 4


def test_partial_cell_credit() -> None:
    completion = json.dumps(
        {
            "reasoning": "Mostly right.",
            "solution": {
                "House 1": {"Name": "Arnold", "Drink": "tea"},
                "House 2": {"Name": "Peter", "Drink": "coffee"},
            },
        }
    )
    res = score_grid_prediction(completion, SAMPLE_SOLUTION)
    assert res.parsed is True
    assert res.solved is False
    assert res.correct_cells == 3
    assert res.total_cells == 4
    assert res.cell_accuracy == pytest.approx(0.75)


@pytest.mark.parametrize(
    "bad_completion",
    [
        "",
        "I cannot solve this puzzle.",
        '{"reasoning": "no solution key"}',
        '{"reasoning": "null solution", "solution": null}',
        '{"reasoning": "list solution", "solution": ["House 1"]}',
        '{"reasoning": "truncated", "solution": {"House 1": {"Name": "Arnold"',
    ],
)
def test_unparseable_or_invalid_solution_marks_no_answer(bad_completion: str) -> None:
    res = score_grid_prediction(bad_completion, SAMPLE_SOLUTION)
    assert res.parsed is False
    assert res.solved is False
    assert res.correct_cells == 0
    assert res.total_cells == 4
    assert res.cell_accuracy == pytest.approx(0.0)
    assert res.predicted_table is None


def test_malformed_house_and_cell_types_do_not_crash() -> None:
    completion = json.dumps(
        {
            "reasoning": "weird types",
            "solution": {
                "House 1": {"Name": None, "Drink": [], "Extra": {"nested": True}},
                "House 2": ["not", "a", "dict"],
            },
        }
    )
    res = score_grid_prediction(completion, SAMPLE_SOLUTION)
    assert res.parsed is True
    assert res.solved is False
    assert res.correct_cells == 0


def test_normalize_cell_value_edge_cases() -> None:
    assert normalize_cell_value("  Blue ") == "blue"
    assert normalize_cell_value(["Red", "Blue"]) == "red"
    assert normalize_cell_value(42) == "42"
    assert normalize_cell_value(None) is None
    assert normalize_cell_value("") is None
    assert normalize_cell_value("   ") is None
    assert normalize_cell_value([]) is None
    assert normalize_cell_value(True) is None
    assert normalize_cell_value({"a": 1}) is None


def test_extract_solution_payload_ignores_trailing_non_solution_json() -> None:
    valid = json.dumps({"reasoning": "done", "solution": SAMPLE_SOLUTION})
    trailing = json.dumps({"status": "complete"})
    extracted = extract_solution_payload(f"{valid}\n{trailing}")
    assert extracted is not None
    assert extracted["solution"] == SAMPLE_SOLUTION


def test_micro_cell_accuracy_weights_by_cell_count() -> None:
    from inspect_ai.scorer import MetricProtocol, SampleScore, Score

    from zebralogic.scorer import micro_cell_accuracy

    metric_fn = cast(MetricProtocol, micro_cell_accuracy())
    # Puzzle 1: 2x2 solved (4/4 = 1.0); Puzzle 2: 6x6 unsolved (0/36 = 0.0).
    # Macro cell accuracy = 0.50, micro cell accuracy = 4 / 40 = 0.10.
    scores = [
        SampleScore(
            sample_id="p1",
            score=Score(value={"correct_cells": 4.0, "total_cells": 4.0}),
        ),
        SampleScore(
            sample_id="p2",
            score=Score(value={"correct_cells": 0.0, "total_cells": 36.0}),
        ),
    ]
    assert metric_fn(scores) == pytest.approx(0.10)
    empty_result = metric_fn([])
    assert isinstance(empty_result, float)
    assert math.isnan(empty_result)


def test_micro_cell_accuracy_epoch_reduction() -> None:
    from pytest_inspect_evals.metrics import (
        assert_agreeing_epochs_change_nothing,
        run_metrics,
    )

    from zebralogic.scorer import micro_cell_accuracy

    sample_scores = [
        {"correct_cells": 4.0, "total_cells": 4.0},
        {"correct_cells": 18.0, "total_cells": 36.0},
    ]
    assert_agreeing_epochs_change_nothing([micro_cell_accuracy()], sample_scores)

    # Sample 0: 4/4 in epoch 1, 2/4 in epoch 2 -> mean 3.0 / 4.0
    # Sample 1: 0/36 in epoch 1, 36/36 in epoch 2 -> mean 18.0 / 36.0
    # Micro cell accuracy under mean reducer = (3.0 + 18.0) / (4.0 + 36.0) = 21 / 40 = 0.525
    reduced = run_metrics(
        [micro_cell_accuracy()],
        [
            [
                {"correct_cells": 4.0, "total_cells": 4.0},
                {"correct_cells": 2.0, "total_cells": 4.0},
            ],
            [
                {"correct_cells": 0.0, "total_cells": 36.0},
                {"correct_cells": 36.0, "total_cells": 36.0},
            ],
        ],
        reducer="mean",
    )
    assert reduced["micro_cell_accuracy"] == pytest.approx(0.525)
