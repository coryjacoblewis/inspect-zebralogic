"""Prompt templates for ZebraLogic (Grid Mode).

Matches the official ZeroEval `ZEBRA_GRID` one-shot prompt and JSON output
template from Lin et al. (2025), "ZebraLogic: On the Scaling Limits of LLMs
for Logical Reasoning" (https://arxiv.org/abs/2502.01100v2).
"""

import json
from typing import Any

ZEBRA_GRID_TEMPLATE = """
# Example Puzzle

There are 3 houses, numbered 1 to 3 from left to right, as seen from across the street. Each house is occupied by a different person. Each house has a unique attribute for each of the following characteristics:
 - Each person has a unique name: `Peter`, `Eric`, `Arnold`.
 - Each person has a unique favorite drink: `tea`, `water`, `milk`

## Clues for the Example Puzzle

1. Peter is in the second house.
2. Arnold is directly left of the one who only drinks water.
3. The one who only drinks water is directly left of the person who likes milk.

## Answer to the Example Puzzle

{
    "reasoning": "Given Clue 1, we know Peter is in House 2. According to Clue 2, Arnold is directly left of the one who only drinks water. The person in House 3 cannot be on the left of anyone, so Arnold must be in House 1. Thus, Peter drinks water, and Eric lives in House 3. Then, according to Clue 3, Eric drinks milk. Therefore, Arnold drinks tea.",
    "solution": {
        "House 1": {
            "Name": "Arnold",
            "Drink": "tea"
        },
        "House 2": {
            "Name": "Peter",
            "Drink": "water"
        },
        "House 3": {
            "Name": "Eric",
            "Drink": "milk"
        }
    }
}

# Puzzle to Solve

{puzzle}


# Instruction

Now please solve the above puzzle. Present your reasoning and solution in the following json format:

{json_template}

"""


def build_json_template(header: list[str], num_houses: int) -> dict[str, Any]:
    """Construct the blank JSON answer schema for a puzzle grid.

    Args:
        header: Column names from the dataset solution, starting with `"House"`.
        num_houses: Number of houses (rows) in the puzzle.

    Returns:
        Dictionary with `"reasoning"` and `"solution"` placeholders matching
        ZeroEval's `apply_lgp_grid_template`.

    Raises:
        ValueError: If `header` does not start with `"House"` or `num_houses < 1`.
    """
    if not header or header[0] != "House":
        raise ValueError(f"Expected first header column to be 'House', got {header!r}")
    if num_houses < 1:
        raise ValueError(f"Expected at least 1 house, got {num_houses}")

    feature_columns = header[1:]
    solution_template: dict[str, dict[str, str]] = {
        f"House {i + 1}": dict.fromkeys(feature_columns, "___") for i in range(num_houses)
    }
    return {"reasoning": "___", "solution": solution_template}


def format_zebralogic_prompt(puzzle: str, header: list[str], num_houses: int) -> str:
    """Render the official ZebraLogic Grid Mode prompt for one puzzle.

    Args:
        puzzle: Natural-language puzzle description and clues.
        header: Solution column names starting with `"House"`.
        num_houses: Number of houses in the puzzle.

    Returns:
        Formatted one-shot prompt string ready for generation.
    """
    template_dict = build_json_template(header=header, num_houses=num_houses)
    json_str = json.dumps(template_dict, indent=4)
    return ZEBRA_GRID_TEMPLATE.replace("{puzzle}", puzzle).replace("{json_template}", json_str)
