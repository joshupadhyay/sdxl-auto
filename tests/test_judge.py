"""Smoke test for the Tier 2 judge against an existing baseline image.

A baseline produced by the locked H100 stack should pass the Hopper judge
(verdict PASS or BORDERLINE; a FAIL would indicate either the judge prompt is
too strict OR the baseline is bad — both worth catching).

Requires:
    - OPENAI_API_KEY in env
    - At least one PNG in outputs/h100_baselines_tmp/ (run seed_h100_baselines.py first)
    - data/prompts.json (the source-of-truth prompts; this test loads the matching one)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from harness.judge import judge_image
from harness.types import JudgeResult

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_PATH = REPO_ROOT / "data" / "prompts.json"
BASELINE_DIR = REPO_ROOT / "outputs" / "h100_baselines_tmp"
PROMPT_PREFIX = "hopper style painting, "


def _require_env() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set; skipping judge smoke test")
    if not BASELINE_DIR.exists() or not list(BASELINE_DIR.glob("*.png")):
        pytest.skip(
            f"No baseline images at {BASELINE_DIR}; "
            "run scripts/seed_h100_baselines.py first"
        )
    if not PROMPTS_PATH.exists():
        pytest.skip(f"No prompts at {PROMPTS_PATH}")


@pytest.fixture(scope="module")
def baseline_with_prompt() -> tuple[Path, str]:
    """Pick a stable, known-good baseline + its full (prefixed) prompt."""
    _require_env()
    prompts = json.loads(PROMPTS_PATH.read_text())
    target_id = "nature_001"
    entry = next((p for p in prompts if p["id"] == target_id), None)
    if entry is None:
        pytest.skip(f"Prompt {target_id} not in {PROMPTS_PATH}")
    image_path = BASELINE_DIR / f"{target_id}.png"
    if not image_path.exists():
        pytest.skip(f"Baseline image not found: {image_path}")
    return image_path, PROMPT_PREFIX + entry["prompt"]


def test_judge_returns_valid_result(baseline_with_prompt: tuple[Path, str]) -> None:
    image_path, prompt = baseline_with_prompt
    result = judge_image(
        candidate_image=image_path,
        prompt=prompt,
        include_references=False,  # smoke test stays self-contained
    )
    assert isinstance(result, JudgeResult)
    assert result.verdict in {"PASS", "FAIL", "BORDERLINE"}
    assert 0 <= result.score <= 5
    assert isinstance(result.critique, str) and result.critique
    assert set(result.rubric.keys()) == {
        "style_adherence",
        "palette",
        "light_geometry",
        "composition",
        "prompt_fidelity",
    }
    for v in result.rubric.values():
        assert 0 <= v <= 5


def test_baseline_passes_judge(baseline_with_prompt: tuple[Path, str]) -> None:
    """A baseline produced by our locked stack should not be rejected as not-Hopper.

    If this fails, either:
      - The judge prompt is too strict (tighten or loosen rubric thresholds)
      - The baseline really is failing the rubric (worth investigating)
    """
    image_path, prompt = baseline_with_prompt
    result = judge_image(
        candidate_image=image_path,
        prompt=prompt,
        include_references=False,
    )
    assert result.verdict in {"PASS", "BORDERLINE"}, (
        f"Baseline rejected by judge!\n"
        f"  verdict: {result.verdict}\n"
        f"  score: {result.score:.2f}/5\n"
        f"  rubric: {result.rubric}\n"
        f"  critique: {result.critique}"
    )
