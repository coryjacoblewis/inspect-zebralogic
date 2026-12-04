# ZebraLogic (Inspect AI)

[![CI](https://github.com/coryjacoblewis/inspect-zebralogic/actions/workflows/ci.yml/badge.svg)](https://github.com/coryjacoblewis/inspect-zebralogic/actions/workflows/ci.yml)
[![Eval Checks](https://github.com/coryjacoblewis/inspect-zebralogic/actions/workflows/eval-checks.yml/badge.svg)](https://github.com/coryjacoblewis/inspect-zebralogic/actions/workflows/eval-checks.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An [Inspect AI](https://inspect.aisi.org.uk/) implementation of **ZebraLogic (Grid Mode)** from *ZebraLogic: On the Scaling Limits of LLMs for Logical Reasoning* (Lin et al., ICML 2025, [arXiv:2502.01100v2](https://arxiv.org/abs/2502.01100v2)).

ZebraLogic evaluates deductive constraint-satisfaction reasoning across 1,000 logic grid puzzles spanning 25 grid sizes (`2x2` through `6x6`, 40 puzzles each), exposing how language model accuracy scales with combinatorial search space complexity.

Contributed by [@coryjacoblewis](https://github.com/coryjacoblewis).

![ZebraLogic scaling across 2x2 through 6x6 grid sizes: gemini-3.5-flash-lite accuracy cliff vs. gemini-4-hydrogen accuracy and mean reasoning token scaling](assets/scaling_heatmaps.svg)

*Full 1,000-puzzle evaluation comparing non-reasoning `gemini-3.5-flash-lite` (55.0% accuracy) against reasoning `gemini-4-hydrogen` (99.7% accuracy, ~48× test-time compute scaling). See [Evaluation Report](#evaluation-report) for summary metrics, exact tables, and error analysis.*

## Usage

Clone the repository and install dependencies with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/coryjacoblewis/inspect-zebralogic.git
cd inspect-zebralogic
uv sync
cp .env.example .env
```

Configure credentials in `.env` for any Inspect-supported model provider (`uv sync` includes `google-genai` for Google Developer API `google/...` and Vertex AI `google/vertex/...`; other providers such as OpenAI or Anthropic require their respective SDKs), then run the evaluation:

```bash
uv run inspect eval zebralogic --model google/gemini-4-hydrogen
```

You can also run directly against the task module or pass task parameters:

```bash
uv run inspect eval src/zebralogic/zebralogic.py@zebralogic --model google/gemini-4-hydrogen --limit 20
uv run inspect eval zebralogic --model google/gemini-4-hydrogen -T difficulty=hard
uv run inspect eval zebralogic --model google/gemini-4-hydrogen -T size_bucket=xl
uv run inspect eval zebralogic --model google/gemini-4-hydrogen -T sizes=2x2,4x4,6x6
```

Or import the task from Python:

```python
from inspect_ai import eval
from zebralogic import zebralogic

eval(zebralogic(), model="google/gemini-4-hydrogen")
```

View evaluation logs interactively:

```bash
uv run inspect view
```

## Options

Standard Inspect AI flags control sampling, concurrency, and generation settings:

```bash
uv run inspect eval zebralogic --model google/gemini-4-hydrogen --limit 50
uv run inspect eval zebralogic --model google/gemini-4-hydrogen --max-connections 20
uv run inspect eval zebralogic --model google/gemini-4-hydrogen --temperature 0.0
```

## Parameters

### `zebralogic`

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `difficulty` | `"easy" \| "hard" \| None` | `None` | Filter to the official Easy (280 puzzles) or Hard (720 puzzles) tier. |
| `size_bucket` | `"small" \| "medium" \| "large" \| "xl" \| None` | `None` | Filter to Small (320), Medium (280), Large (200), or XL (200) grids. |
| `sizes` | `list[str] \| str \| None` | `None` | Comma-separated string or list of grid sizes (e.g. `"2*2,5*6"` or `"2x2,5x6"`). |
| `shuffle` | `bool` | `False` | Whether to shuffle dataset order. |
| `seed` | `int` | `42` | Random seed used when `shuffle=True`. |
| `solver` | `Solver \| None` | `None` | Custom Inspect `Solver` override (defaults to `generate()`). |
| `scorer` | `Scorer \| None` | `None` | Custom Inspect `Scorer` override (defaults to `zebralogic_scorer()`). |

## Dataset

* **Source:** [`WildEval/ZebraLogic`](https://huggingface.co/datasets/WildEval/ZebraLogic) (`grid_mode`, `test` split), pinned to commit `0a473f5a0054835754ed156d5a79c6ce27178bb1`.
* **Why `WildEval/ZebraLogic`:** The public `allenai/ZebraLogicBench` mirror masks ground-truth answers with `"___"` placeholders, whereas the authors' public `WildEval/ZebraLogic` release contains all 1,000 unmasked solutions without gating.
* **Composition:** 1,000 puzzles across 25 grid dimensions (`2*2` through `6*6`, 40 puzzles per dimension), totaling 16,000 individual grid cells:
  * **Difficulty tiers:** Easy (`2*2`–`2*6`, `3*2`, `3*3`: 280 puzzles) and Hard (all remaining 18 sizes: 720 puzzles).
  * **Complexity buckets:**
    * Small (`2*2`–`2*6`, `3*2`, `3*3`, `4*2`: 320 puzzles)
    * Medium (`3*4`–`3*6`, `4*3`, `4*4`, `5*2`, `6*2`: 280 puzzles)
    * Large (`4*5`, `4*6`, `5*3`, `5*4`, `6*3`: 200 puzzles)
    * XL (`5*5`, `5*6`, `6*4`, `6*5`, `6*6`: 200 puzzles)
* **Sample mapping:** Each record uses its original `id` (`lgp-test-{N}x{M}-{k}`), renders the official ZeroEval one-shot `ZEBRA_GRID` prompt with a puzzle-specific JSON schema template, stores the canonical JSON solution table in `target`, and attaches grid dimensions and tier tags in `metadata`.

## Scoring

Grading is 100% deterministic with no LLM judge:

1. **JSON extraction:** Extracts the last complete JSON object containing a dictionary `"solution"` field, tolerating outer or embedded Markdown code fences, braces inside `"reasoning"` strings, stray quotes in surrounding prose, and raw newlines inside string fields.
2. **Cell normalization:** Compares each expected `(house, feature)` cell case-insensitively after stripping whitespace, unwrapping the first element of non-empty lists (matching ZeroEval).
3. **Reported metrics:**
   * **`puzzle_accuracy`:** Exact-match puzzle solve rate (`mean`, `stderr`), plus grouped accuracy by `difficulty` (`easy` / `hard`) and `size_bucket` (`small` / `medium` / `large` / `xl`).
   * **`micro_cell_accuracy`:** Official paper `Cell Acc` (`sum(correct_cells) / sum(total_cells)` across all puzzles, weighted by grid cell count and safe across epoch reducers).
   * **`cell_accuracy`:** Macro-averaged per-puzzle cell accuracy (`mean`, `stderr`).
   * **`no_answer`:** Fraction of completions from which no valid JSON solution could be parsed.

## Deviations from the Original Implementation

| What changed | Why | Expected effect on scores |
| --- | --- | --- |
| Uses `WildEval/ZebraLogic` (pinned commit `0a473f5a0054...`) instead of `allenai/ZebraLogicBench` + gated `allenai/ZebraLogicBench-private` | Allows reproducible, non-gated evaluation via Inspect AI without requiring manual Hugging Face access approval | None — same 1,000 `grid_mode` puzzles and ground-truth solutions |
| String-aware JSON extraction with Markdown fence handling, `raw_decode`, and `"solution": {...}` sub-object fallback | Prevents false `no_answer` failures when models wrap JSON in ```` ```json ```` fences or include `{}` / unescaped quotes inside long `"reasoning"` traces while outputting a valid `"solution"` object | Reduces spurious parse failures on long-CoT outputs without relaxing cell or grid grading |
| Safe handling of numeric or malformed cell values instead of raising `ValueError` | Prevents scorer crashes on non-string cell outputs (`int`, `dict`, `bool`, empty lists) while scoring invalid types as incorrect | None on well-formed outputs; avoids evaluation aborts on malformed outputs |

## Architecture

```mermaid
flowchart LR
    HF["WildEval/ZebraLogic<br/>(grid_mode, pinned SHA)"] --> DS["dataset.py<br/>record_to_sample + filters"]
    PR["prompts.py<br/>Official ZEBRA_GRID 1-shot"] --> DS
    DS --> TASK["zebralogic.py<br/>@task zebralogic()"]
    TASK --> SOLVER["Solver<br/>generate() (overridable)"]
    SOLVER --> SCORER["scorer.py + scoring.py<br/>JSON extract & grid grading"]
    SCORER --> METRICS["Metrics<br/>puzzle_accuracy (overall/easy/hard/S-M-L-XL)<br/>micro_cell_accuracy, cell_accuracy, no_answer"]
```

## Evaluation Report

Full-dataset runs across all 1,000 puzzles (16,000 cells, `epochs=1`, `--max-connections 30`, Vertex AI `global`):

| Model | Puzzle Acc | Micro Cell Acc | Macro Cell Acc | Easy (280) | Hard (720) | Small (320) | Medium (280) | Large (200) | XL (200) | No-Answer | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `google/vertex/gemini-3.5-flash-lite` | **55.0%** (±1.6%) | **64.5%** | 74.9% | 91.4% | 40.8% | 88.7% | 71.1% | 26.0% | 7.5% | 0.7% | 4m 13s |
| `google/vertex/gemini-4-hydrogen` | **99.7%** (±0.2%) | **99.5%** | 99.7% | 100.0% | 99.6% | 100.0% | 100.0% | 100.0% | 98.5% | 0.1% | 15m 43s |

### Scaling Across Grid Sizes (`2x2` → `6x6`, 40 Puzzles per Cell)

See the [scaling heatmap figure](#zebralogic-inspect-ai) above for a side-by-side visualization across all 25 grid dimensions, or expand below for the exact per-grid numbers:

<details>
<summary>Exact per-grid tables (25 grid sizes)</summary>

**`gemini-3.5-flash-lite` (non-reasoning; Puzzle Accuracy %):**

| Houses \ Features | M=2 | M=3 | M=4 | M=5 | M=6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **N=2** | 97.5% | 95.0% | 95.0% | 92.5% | 87.5% |
| **N=3** | 90.0% | 82.5% | 90.0% | 70.0% | 60.0% |
| **N=4** | 70.0% | 70.0% | 57.5% | 32.5% | 20.0% |
| **N=5** | 80.0% | 37.5% | 17.5% | 12.5% | 10.0% |
| **N=6** | 70.0% | 22.5% | 12.5% | 2.5% | 0.0% |

**`gemini-4-hydrogen` (reasoning; Puzzle Accuracy % & mean reasoning tokens):**

| Houses \ Features | M=2 | M=3 | M=4 | M=5 | M=6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **N=2** | 100.0% *(159)* | 100.0% *(258)* | 100.0% *(357)* | 100.0% *(432)* | 100.0% *(566)* |
| **N=3** | 100.0% *(371)* | 100.0% *(597)* | 100.0% *(721)* | 100.0% *(909)* | 100.0% *(1,086)* |
| **N=4** | 100.0% *(608)* | 100.0% *(937)* | 100.0% *(1,391)* | 100.0% *(1,955)* | 100.0% *(2,332)* |
| **N=5** | 100.0% *(928)* | 100.0% *(1,472)* | 100.0% *(2,214)* | 100.0% *(3,438)* | 95.0% *(4,462)* |
| **N=6** | 100.0% *(1,347)* | 100.0% *(2,315)* | 100.0% *(3,542)* | 100.0% *(4,456)* | 97.5% *(7,679)* |

</details>

### Key Empirical Findings

* **Classic complexity cliff vs. test-time compute:** Non-reasoning `gemini-3.5-flash-lite` exhibits the exact ZebraLogic accuracy collapse reported in Lin et al. (2025), dropping from 97.5% on `2x2` to 0.0% on `6x6`. By contrast, `gemini-4-hydrogen` scales its reasoning budget ~48× across the grid (`159` → `7,679` mean reasoning tokens) to reach 100% on 23 of 25 grid sizes and 98.5% on XL grids.
* **Error autopsy on the 3 `gemini-4-hydrogen` misses:** All 3 occurred on the largest grids (`5x6` and `6x6`) after 9k–17k reasoning tokens: one wrong assignment (`lgp-test-5x6-2`, 11/30 cells), one hedged disjunction output (`lgp-test-5x6-16`), and one false-contradiction refusal (`lgp-test-6x6-28`).

## Development & Quality Checks

```bash
uv sync
uv run ruff format --check
uv run ruff check
uv run basedpyright src tests
uv run pytest
uv run inspect-evals-lint --all
```

To skip live Hugging Face download tests during fast local iteration:

```bash
RUN_DATASET_DOWNLOAD_TESTS=0 uv run pytest
```

## Citation

If you use ZebraLogic in your work, please cite the original paper:

```bibtex
@inproceedings{lin2025zebralogic,
  title     = {ZebraLogic: On the Scaling Limits of LLMs for Logical Reasoning},
  author    = {Lin, Bill Yuchen and Le Bras, Ronan and Richardson, Kyle and Sabharwal, Ashish and Poovendran, Radha and Clark, Peter and Choi, Yejin},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year      = {2025},
  series    = {Proceedings of Machine Learning Research},
  volume    = {267},
  pages     = {37889--37905},
  url       = {https://proceedings.mlr.press/v267/lin25i.html}
}
```

## License

Released under the [MIT License](LICENSE).
