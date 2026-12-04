import json

import pytest

from zebralogic.prompts import build_json_template, format_zebralogic_prompt


def test_build_json_template_structure() -> None:
    template = build_json_template(header=["House", "Name", "Color"], num_houses=2)
    assert template == {
        "reasoning": "___",
        "solution": {
            "House 1": {"Name": "___", "Color": "___"},
            "House 2": {"Name": "___", "Color": "___"},
        },
    }


def test_build_json_template_rejects_invalid_header() -> None:
    with pytest.raises(ValueError, match="House"):
        build_json_template(header=["Person", "Color"], num_houses=2)

    with pytest.raises(ValueError, match="House"):
        build_json_template(header=[], num_houses=2)


def test_build_json_template_rejects_non_positive_houses() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        build_json_template(header=["House", "Name"], num_houses=0)


def test_format_zebralogic_prompt_contains_example_puzzle_and_schema() -> None:
    puzzle_text = "There are 2 houses. Clues: 1. Alice is in House 1."
    prompt = format_zebralogic_prompt(
        puzzle=puzzle_text,
        header=["House", "Name", "Drink"],
        num_houses=2,
    )
    assert "# Example Puzzle" in prompt
    assert puzzle_text in prompt
    assert "{puzzle}" not in prompt
    assert "{json_template}" not in prompt

    expected_schema = json.dumps(
        build_json_template(["House", "Name", "Drink"], num_houses=2),
        indent=4,
    )
    assert expected_schema in prompt
