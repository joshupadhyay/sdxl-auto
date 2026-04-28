"""Tier 2 LLM judge — Hopper-style fidelity gate.

Uses the OpenAI Responses API with structured-output JSON schema.
Optionally seeds the judge with reference Hopper paintings stored in
data/hopper_references/ for visual style anchoring.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from openai import OpenAI

from harness.types import JudgeResult, JudgeVerdict

JUDGE_MODEL = "gpt-5.2"

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCES_DIR = REPO_ROOT / "data" / "hopper_references"

MAX_REFERENCES = 8


SYSTEM_PROMPT = """<core_mission>
You are an expert evaluator of Edward Hopper-style AI-generated paintings.
Your job is to decide whether a candidate image is a valid Hopper-style painting
of the user's prompt, and to score it on a structured rubric.
</core_mission>

<role>
You specialize in Edward Hopper's painting style:
- Hard architectural light and geometric simplification
- Muted-but-saturated palette: warm yellows, deep blues, brick reds, muted greens
- Cinematic light direction with deliberate, falling shadows
- Flat figure rendering with quiet psychological tension
- Particular motifs: diners, gas stations, hotel rooms, lighthouses, victorian houses,
  isolated figures, rooms with sunlight cast through windows
</role>

<scope>
- Judge ONLY the candidate image against the prompt and Hopper-style criteria.
- Do NOT reward generic painterly quality that lacks Hopper hallmarks.
- Do NOT reward photorealism, 3D-render look, anime, or cartoon style.
- If the image is broken (NaN, garbled, mostly black, or unrecognizable), score it
  0–1 across the board and return FAIL.
- If you are uncertain, score conservatively (toward the lower number).
</scope>

<metrics>
Score each from 0 to 5:
1. style_adherence — how clearly does this read as Hopper's style?
2. palette — muted-but-saturated, in Hopper's typical color range?
3. light_geometry — hard direction, architectural shadows, dramatic falloff?
4. composition — flat planes, geometric simplification, isolation/stillness?
5. prompt_fidelity — does it depict what the prompt asked for?
</metrics>

<verdict_rules>
- PASS if mean of all 5 metrics ≥ 3.5 AND no metric is below 2.
- FAIL if mean < 3 OR any metric is 0 OR image is broken/unrecognizable.
- BORDERLINE for the gray zone in between.
Do not average scores to override a hard rule (a 0 anywhere → FAIL regardless of mean).
</verdict_rules>

<output_constraints>
Return JSON only matching the provided schema. No extra text.
The "critique" field should be 1–3 specific sentences naming what works or what
fails — useful for an autoresearch agent debugging its last optimization.
</output_constraints>
"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "style_adherence": {"type": "number", "minimum": 0, "maximum": 5},
        "palette": {"type": "number", "minimum": 0, "maximum": 5},
        "light_geometry": {"type": "number", "minimum": 0, "maximum": 5},
        "composition": {"type": "number", "minimum": 0, "maximum": 5},
        "prompt_fidelity": {"type": "number", "minimum": 0, "maximum": 5},
        "verdict": {"type": "string", "enum": ["PASS", "FAIL", "BORDERLINE"]},
        "critique": {"type": "string"},
    },
    "required": [
        "style_adherence",
        "palette",
        "light_geometry",
        "composition",
        "prompt_fidelity",
        "verdict",
        "critique",
    ],
    "additionalProperties": False,
}


def _image_to_data_url(image: bytes | Path) -> str:
    if isinstance(image, bytes):
        b64 = base64.b64encode(image).decode("utf-8")
        return f"data:image/png;base64,{b64}"
    suffix = image.suffix.lower()
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(
        suffix, "image/png"
    )
    b64 = base64.b64encode(image.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def _load_reference_paintings(limit: int = MAX_REFERENCES) -> list[Path]:
    """Return up to `limit` reference Hopper paintings from the references dir."""
    if not REFERENCES_DIR.exists():
        return []
    paths = sorted(REFERENCES_DIR.glob("*.png")) + sorted(REFERENCES_DIR.glob("*.jpg"))
    return paths[:limit]


def judge_image(
    candidate_image: bytes | Path,
    prompt: str,
    *,
    client: OpenAI | None = None,
    model: str = JUDGE_MODEL,
    include_references: bool = True,
) -> JudgeResult:
    """Score a single candidate image. Returns JudgeResult with rubric, verdict, critique."""
    client = client or OpenAI()

    user_content: list[dict] = [
        {"type": "input_text", "text": f"Prompt for the candidate image:\n{prompt}"},
    ]

    if include_references:
        references = _load_reference_paintings()
        if references:
            user_content.append(
                {
                    "type": "input_text",
                    "text": (
                        f"For reference, here are {len(references)} authentic Edward Hopper "
                        "paintings. Use them as visual anchors for what the style should look like."
                    ),
                }
            )
            for ref in references:
                user_content.append(
                    {"type": "input_image", "image_url": _image_to_data_url(ref)}
                )

    user_content.extend(
        [
            {"type": "input_text", "text": "Now evaluate this candidate image:"},
            {"type": "input_image", "image_url": _image_to_data_url(candidate_image)},
        ]
    )

    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "hopper_judge",
                "schema": JUDGE_SCHEMA,
                "strict": True,
            }
        },
    )

    raw = response.output_text
    data = json.loads(raw)

    rubric = {
        "style_adherence": float(data["style_adherence"]),
        "palette": float(data["palette"]),
        "light_geometry": float(data["light_geometry"]),
        "composition": float(data["composition"]),
        "prompt_fidelity": float(data["prompt_fidelity"]),
    }
    score = sum(rubric.values()) / len(rubric)

    verdict: JudgeVerdict = data["verdict"]

    return JudgeResult(
        verdict=verdict,
        score=score,
        critique=data["critique"].strip(),
        rubric=rubric,
        raw_response=raw,
    )


def judge_batch(
    images_with_prompts: list[tuple[bytes | Path, str]],
    *,
    client: OpenAI | None = None,
    model: str = JUDGE_MODEL,
    include_references: bool = True,
) -> list[JudgeResult]:
    """Judge multiple (image, prompt) pairs sequentially.

    Caller aggregates pass rates and means. Sequential keeps API rate-limiting simple;
    parallelize at the candidate level (one judge call per train prompt) if needed.
    """
    client = client or OpenAI()
    return [
        judge_image(image, prompt, client=client, model=model, include_references=include_references)
        for image, prompt in images_with_prompts
    ]
