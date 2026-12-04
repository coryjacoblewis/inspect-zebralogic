"""ZebraLogic (Grid Mode) logical reasoning evaluation for Inspect AI.

Implements the constraint-satisfaction logic grid benchmark from:
Bill Yuchen Lin et al. (2025), "ZebraLogic: On the Scaling Limits of LLMs
for Logical Reasoning" (https://arxiv.org/abs/2502.01100v2).
"""

from inspect_ai import Task, task
from inspect_ai.scorer import Scorer
from inspect_ai.solver import Solver, generate
from inspect_evals_utils.metadata import load_eval_version

from zebralogic.dataset import (
    DifficultyFilter,
    SizeBucketFilter,
    load_zebralogic_dataset,
)
from zebralogic.scorer import zebralogic_scorer

EVAL_VERSION = load_eval_version(__file__)


@task
def zebralogic(
    difficulty: DifficultyFilter | None = None,
    size_bucket: SizeBucketFilter | None = None,
    sizes: list[str] | str | None = None,
    shuffle: bool = False,
    seed: int = 42,
    solver: Solver | None = None,
    scorer: Scorer | None = None,
) -> Task:
    """Evaluate logical reasoning on the ZebraLogic Grid Mode benchmark.

    Loads the 1,000 constraint-satisfaction logic grid puzzles (sizes 2x2 through
    6x6) from `WildEval/ZebraLogic` at a pinned Hugging Face commit revision,
    formats each puzzle with the official ZeroEval one-shot JSON template, and
    grades outputs deterministically at both the puzzle and cell level.

    Args:
        difficulty: Optional difficulty split (`"easy"` = 280 puzzles,
            `"hard"` = 720 puzzles). Defaults to `None` (all 1,000 puzzles).
        size_bucket: Optional 4-tier complexity bucket (`"small"`, `"medium"`,
            `"large"`, or `"xl"`). Defaults to `None` (all sizes).
        sizes: Optional grid size filter, e.g. `"2*2,3*3"` or `["5*6", "6*6"]`
            (accepts `"*"` or `"x"`). Defaults to `None` (all 25 grid sizes).
        shuffle: Whether to shuffle puzzle order. Defaults to `False`.
        seed: Random seed used when `shuffle=True`. Defaults to `42`.
        solver: Optional custom Inspect `Solver` (defaults to `generate()`).
        scorer: Optional custom Inspect `Scorer` (defaults to `zebralogic_scorer()`).

    Returns:
        Configured Inspect `Task` for ZebraLogic Grid Mode.
    """
    return Task(
        dataset=load_zebralogic_dataset(
            difficulty=difficulty,
            size_bucket=size_bucket,
            sizes=sizes,
            shuffle=shuffle,
            seed=seed,
        ),
        solver=solver if solver is not None else generate(),
        scorer=scorer if scorer is not None else zebralogic_scorer(),
        version=EVAL_VERSION,
    )
