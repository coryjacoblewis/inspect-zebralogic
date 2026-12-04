"""Inspect AI scorer and epoch-safe metrics for ZebraLogic (Grid Mode)."""

import json
from collections.abc import Mapping
from typing import Any

from inspect_ai.scorer import (
    MetricProtocol,
    SampleScore,
    Score,
    Scorer,
    Target,
    grouped,
    mean,
    metric,
    scorer,
    stderr,
    value_to_float,
)
from inspect_ai.solver import TaskState

from zebralogic.scoring import score_grid_prediction


@metric
def micro_cell_accuracy() -> MetricProtocol:
    """Compute micro-averaged cell accuracy (`sum(correct_cells) / sum(total_cells)`).

    Matches the official ZeroEval `Cell Acc` metric, weighting each puzzle by its
    cell count rather than averaging per-puzzle ratios equally. Safe across all
    Inspect epoch reducers.
    """
    to_float = value_to_float()

    def compute(scores: list[SampleScore]) -> float:
        correct_cells = 0.0
        total_cells = 0.0
        for sample_score in scores:
            val = sample_score.score.value
            if isinstance(val, Mapping):
                raw_correct = val.get("correct_cells")
                raw_total = val.get("total_cells")
                if raw_correct is not None and raw_total is not None:
                    correct_cells += to_float(raw_correct)
                    total_cells += to_float(raw_total)
        return correct_cells / total_cells if total_cells > 0.0 else float("nan")

    return compute


def _resolve_solution_table(state: TaskState, target: Target) -> dict[str, dict[str, str]]:
    table: Any = state.metadata.get("solution_table")
    if isinstance(table, dict):
        return table
    parsed: Any = json.loads(target.text)
    if not isinstance(parsed, dict):
        raise ValueError("Target does not contain a valid ZebraLogic solution table JSON object.")
    return parsed


@scorer(
    metrics=[
        {
            "puzzle_accuracy": [
                mean(),
                stderr(),
                grouped(
                    mean(),
                    group_key="difficulty",
                    all=False,
                    name_template="{group_name}_puzzle_accuracy",
                ),
                grouped(
                    mean(),
                    group_key="size_bucket",
                    all=False,
                    name_template="{group_name}_puzzle_accuracy",
                ),
            ],
            "cell_accuracy": [mean(), stderr()],
            "no_answer": [mean()],
        },
        micro_cell_accuracy(),
    ]
)
def zebralogic_scorer() -> Scorer:
    """Deterministic scorer for ZebraLogic Grid Mode puzzles.

    Reports:
        - `puzzle_accuracy`: Exact-match puzzle solve rate (overall, stderr,
          Easy/Hard, and Small/Medium/Large/XL breakdowns).
        - `cell_accuracy`: Macro-averaged per-puzzle cell accuracy.
        - `micro_cell_accuracy`: Official paper cell accuracy weighted across
          all cells in the dataset.
        - `no_answer`: Fraction of completions without a parseable JSON solution.
    """

    async def score(state: TaskState, target: Target) -> Score:  # ruff: ignore[unused-async]
        solution_table = _resolve_solution_table(state, target)
        result = score_grid_prediction(
            completion=state.output.completion,
            solution_table=solution_table,
        )

        if not result.parsed:
            explanation = f"No valid JSON solution extracted (0/{result.total_cells} cells)."
        elif result.solved:
            explanation = f"Solved ({result.correct_cells}/{result.total_cells} cells matched)."
        else:
            explanation = f"Incorrect ({result.correct_cells}/{result.total_cells} cells matched)."

        return Score(
            value={
                "puzzle_accuracy": 1.0 if result.solved else 0.0,
                "cell_accuracy": result.cell_accuracy,
                "no_answer": 0.0 if result.parsed else 1.0,
                "correct_cells": float(result.correct_cells),
                "total_cells": float(result.total_cells),
            },
            answer=(
                json.dumps(result.predicted_table, sort_keys=True)
                if result.predicted_table is not None
                else ""
            ),
            explanation=explanation,
            metadata={
                "size": state.metadata.get("size"),
                "difficulty": state.metadata.get("difficulty"),
                "size_bucket": state.metadata.get("size_bucket"),
                "parsed": result.parsed,
                "correct_cells": result.correct_cells,
                "total_cells": result.total_cells,
            },
        )

    return score
