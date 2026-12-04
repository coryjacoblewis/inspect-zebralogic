"""Pure-Python JSON extraction and deterministic grid grading for ZebraLogic."""

import json
import re
from dataclasses import dataclass
from typing import Any, TypeGuard

_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n\s*```", re.DOTALL | re.IGNORECASE)
_SOLUTION_KEY_RE = re.compile(r'"solution"\s*:\s*\{')


@dataclass(frozen=True)
class GridEvalResult:
    """Deterministic grading outcome for a single ZebraLogic puzzle completion."""

    solved: bool
    parsed: bool
    correct_cells: int
    total_cells: int
    cell_accuracy: float
    predicted_table: dict[str, Any] | None
    reasoning: str


def _find_top_level_json_objects(text: str) -> list[tuple[int, str]]:
    """Return `(end_pos, substring)` for all top-level `{...}` spans via a string-aware stack.

    Tracks JSON string quotes and backslash escapes only while inside a brace
    block (`depth > 0`), so quotes in surrounding prose (e.g. `6"`) never
    corrupt extraction and braces inside `"reasoning"` strings do not break
    brace matching.
    """
    candidates: list[tuple[int, str]] = []
    depth = 0
    start: int | None = None
    in_string = False
    escaped = False

    for idx, ch in enumerate(text):
        if depth > 0 and in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if depth > 0 and ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append((idx + 1, text[start : idx + 1]))
                start = None

    return candidates


def _try_load_json_dict(raw: str) -> dict[str, Any] | None:
    """Parse a JSON object string, tolerating raw newlines inside strings as in ZeroEval."""
    for candidate in (raw, raw.replace("\n", " ")):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _has_valid_solution(obj: dict[str, Any] | None) -> TypeGuard[dict[str, Any]]:
    return obj is not None and isinstance(obj.get("solution"), dict)


def _extract_via_raw_decode(text: str) -> tuple[int, dict[str, Any]] | None:
    """Fallback scanner that finds the last valid solution dict even after an unclosed `{`."""
    decoder = json.JSONDecoder()
    brace_positions = [idx for idx, ch in enumerate(text) if ch == "{"]
    for pos in reversed(brace_positions):
        try:
            parsed, end_pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and _has_valid_solution(parsed):
            return (end_pos, parsed)
    return None


def _extract_solution_subobject(text: str) -> tuple[int, dict[str, Any]] | None:
    """Fallback extractor for valid `"solution": {...}` blocks when `"reasoning"` has broken escapes."""
    decoder = json.JSONDecoder()
    matches = list(_SOLUTION_KEY_RE.finditer(text))
    for match in reversed(matches):
        brace_pos = match.end() - 1
        try:
            parsed, end_pos = decoder.raw_decode(text, brace_pos)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return (end_pos, {"reasoning": "", "solution": parsed})
    return None


def _find_last_full_solution(text: str) -> tuple[int, dict[str, Any]] | None:
    """Find the rightmost complete JSON object containing a valid `"solution"` dict."""
    direct = _try_load_json_dict(text)
    if _has_valid_solution(direct):
        return (len(text), direct)

    for match in reversed(list(_FENCE_RE.finditer(text))):
        parsed = _try_load_json_dict(match.group(1))
        if _has_valid_solution(parsed):
            return (match.end(), parsed)

    for end_pos, candidate in reversed(_find_top_level_json_objects(text)):
        parsed = _try_load_json_dict(candidate)
        if _has_valid_solution(parsed):
            return (end_pos, parsed)

    return _extract_via_raw_decode(text)


def extract_solution_payload(text: str) -> dict[str, Any] | None:
    """Extract the last complete JSON object containing a dict `"solution"` field.

    Mirrors ZeroEval's `extract_last_complete_json` semantics while tolerating
    Markdown code fences, braces inside `"reasoning"` strings, stray quotes in
    surrounding prose, unclosed earlier braces, and unescaped quotes inside
    `"reasoning"` when the `"solution"` sub-object itself is valid JSON. When
    both a full JSON object and a `"solution": {...}` sub-object appear, the
    rightmost one in the completion is returned.

    Args:
        text: Raw model completion text.

    Returns:
        Parsed JSON dict with a valid `dict` value under `"solution"`, or `None`
        if no valid solution object could be extracted.
    """
    full_match = _find_last_full_solution(text)
    sub_match = _extract_solution_subobject(text)

    if full_match is not None and sub_match is not None:
        return full_match[1] if full_match[0] >= sub_match[0] else sub_match[1]
    if full_match is not None:
        return full_match[1]
    if sub_match is not None:
        return sub_match[1]
    return None


def normalize_cell_value(raw: Any) -> str | None:
    """Normalize a predicted cell value to a lowercase stripped string.

    Matches ZeroEval's normalization (`lower().strip()`, unwrapping single-item
    or first element of a list) while safely handling scalar numbers and
    ignoring malformed types instead of raising.

    Args:
        raw: Predicted cell value from the parsed JSON solution.

    Returns:
        Normalized string value, or `None` if empty or invalid.
    """
    if raw is None or isinstance(raw, bool | dict):
        return None
    if isinstance(raw, list):
        if not raw:
            return None
        return normalize_cell_value(raw[0])
    if isinstance(raw, str | int | float):
        normalized = str(raw).strip().lower()
        return normalized or None
    return None


def score_grid_prediction(
    completion: str,
    solution_table: dict[str, dict[str, str]],
) -> GridEvalResult:
    """Grade one model completion against a ground-truth ZebraLogic grid.

    Args:
        completion: Raw model output text.
        solution_table: Ground-truth mapping `{"House 1": {feature: value, ...}, ...}`.

    Returns:
        `GridEvalResult` with puzzle-level solve flag, cell-level counts,
        parse status, and extracted reasoning.
    """
    total_cells = sum(len(columns) for columns in solution_table.values())
    payload = extract_solution_payload(completion)

    if payload is None:
        return GridEvalResult(
            solved=False,
            parsed=False,
            correct_cells=0,
            total_cells=total_cells,
            cell_accuracy=0.0,
            predicted_table=None,
            reasoning="",
        )

    prediction_table = payload["solution"]
    raw_reasoning = payload.get("reasoning", "")
    reasoning = raw_reasoning if isinstance(raw_reasoning, str) else str(raw_reasoning)

    correct_cells = 0
    for house, expected_columns in solution_table.items():
        predicted_house = prediction_table.get(house)
        if not isinstance(predicted_house, dict):
            continue
        for column, expected_value in expected_columns.items():
            predicted_value = normalize_cell_value(predicted_house.get(column))
            if predicted_value is None:
                continue
            if predicted_value == expected_value.strip().lower():
                correct_cells += 1

    solved = total_cells > 0 and correct_cells == total_cells
    cell_accuracy = (correct_cells / total_cells) if total_cells > 0 else 0.0

    return GridEvalResult(
        solved=solved,
        parsed=True,
        correct_cells=correct_cells,
        total_cells=total_cells,
        cell_accuracy=cell_accuracy,
        predicted_table=prediction_table,
        reasoning=reasoning,
    )
