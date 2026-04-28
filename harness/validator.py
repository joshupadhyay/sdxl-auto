"""Forbidden-zone validator for candidate files.

The autoresearch agent is given freedom to edit the candidate file, but a
validator runs before any deploy to enforce a small list of locked invariants.
Violations return human-readable messages that the agent reads as the failure
critique on the next iteration.

Approach: regex-based checks (cheap, transparent, easy to debug). AST-level
checks would catch a few more cases but add complexity; we can layer them in
later if the agent finds a way to evade the regex rules without breaking the
spirit of the lock.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Required-token rules: each pattern MUST appear at least once in candidate file.
# ---------------------------------------------------------------------------

REQUIRED_PATTERNS: list[tuple[str, str]] = [
    # Pattern (regex), human-readable description
    (
        r'gpu\s*=\s*"H100"',
        'GPU spec must remain `gpu="H100"`',
    ),
    (
        r'MODEL_ID\s*=\s*"stabilityai/stable-diffusion-xl-base-1\.0"',
        'MODEL_ID must remain `"stabilityai/stable-diffusion-xl-base-1.0"`',
    ),
    (
        r'modal\.Volume\.from_name\(\s*"hopper-training-data"',
        'training_data volume must remain `"hopper-training-data"`',
    ),
    (
        r'modal\.Volume\.from_name\(\s*"hopper-model-cache"',
        'model_cache volume must remain `"hopper-model-cache"`',
    ),
    (
        r'class\s+SDXLGenerator\b',
        'class name must remain `SDXLGenerator`',
    ),
    (
        r'enable_memory_snapshot\s*=\s*True',
        '`enable_memory_snapshot=True` must remain (snapshot is required for the runner).',
    ),
    (
        r'@modal\.enter\(snap=True\)',
        '`@modal.enter(snap=True)` must remain on the init method.',
    ),
    (
        r'\.load_lora_weights\(\s*adapter_path\s*\)',
        '`pipeline.load_lora_weights(adapter_path)` must remain (the LoRA must load).',
    ),
    (
        r'adapter_path\s*=\s*f"\{DATA_DIR\}/adapters/\{SNAPSHOT_ADAPTER_NAME\}"',
        'adapter_path must remain `f"{DATA_DIR}/adapters/{SNAPSHOT_ADAPTER_NAME}"`',
    ),
]

# ---------------------------------------------------------------------------
# Forbidden-token rules: pattern MUST NOT appear.
# ---------------------------------------------------------------------------

FORBIDDEN_PATTERNS: list[tuple[str, str]] = [
    (
        r'gpu\s*=\s*"(?!H100")',
        'GPU other than H100 is forbidden.',
    ),
    (
        r'\bos\.system\b',
        '`os.system` is forbidden (no shell escapes from candidate code).',
    ),
    (
        r'\bsubprocess\.',
        '`subprocess` is forbidden.',
    ),
    (
        r'\.put_file\(',
        'Volume mutations from candidate code are forbidden (no `.put_file`).',
    ),
    (
        r'\bmodal\.Volume\.from_name\((?!\s*"hopper-(training-data|model-cache)")',
        'Only the locked volumes (hopper-training-data, hopper-model-cache) may be mounted.',
    ),
]

# ---------------------------------------------------------------------------
# App-name rule: must match `sdxl-auto-h100-(generate|cand-XXX)`.
# ---------------------------------------------------------------------------

APP_NAME_RE = re.compile(
    r'modal\.App\(\s*"(sdxl-auto-h100-(?:generate|cand-[A-Za-z0-9_]+))"\s*\)'
)


@dataclass
class Violation:
    rule_kind: str  # "required_missing" | "forbidden_present" | "app_name_format"
    description: str
    location_hint: str | None = None  # line number or pattern

    def __str__(self) -> str:
        loc = f" (near {self.location_hint})" if self.location_hint else ""
        return f"[{self.rule_kind}] {self.description}{loc}"


def validate_candidate_file(file_content: str, expected_candidate_id: str | None = None) -> list[Violation]:
    """Check a candidate's file content. Returns empty list if all rules pass.

    If `expected_candidate_id` is provided, also enforce the app name matches
    `sdxl-auto-h100-cand-{id}` (or the default `sdxl-auto-h100-generate` for
    the un-rewritten template, which the runner re-applies).
    """
    violations: list[Violation] = []

    # 1. Required tokens must appear.
    for pattern, description in REQUIRED_PATTERNS:
        if not re.search(pattern, file_content):
            violations.append(
                Violation(
                    rule_kind="required_missing",
                    description=f"Missing required token: {description}",
                    location_hint=pattern,
                )
            )

    # 2. Forbidden tokens must not appear.
    for pattern, description in FORBIDDEN_PATTERNS:
        match = re.search(pattern, file_content)
        if match:
            line_no = file_content[: match.start()].count("\n") + 1
            violations.append(
                Violation(
                    rule_kind="forbidden_present",
                    description=description,
                    location_hint=f"line {line_no}",
                )
            )

    # 3. App name must match the allowed pattern.
    app_match = APP_NAME_RE.search(file_content)
    if not app_match:
        violations.append(
            Violation(
                rule_kind="app_name_format",
                description=(
                    "App name must match `sdxl-auto-h100-(generate|cand-XXX)`. "
                    "If you're proposing a candidate, set the app name to "
                    "`sdxl-auto-h100-cand-{candidate_id}`."
                ),
            )
        )
    elif expected_candidate_id is not None:
        expected = f"sdxl-auto-h100-cand-{expected_candidate_id}"
        if app_match.group(1) != expected:
            violations.append(
                Violation(
                    rule_kind="app_name_format",
                    description=f"App name is `{app_match.group(1)}`; expected `{expected}`.",
                )
            )

    return violations


def assert_valid(file_content: str, expected_candidate_id: str | None = None) -> None:
    """Raise ValueError if the candidate file violates any rule."""
    violations = validate_candidate_file(file_content, expected_candidate_id)
    if violations:
        msg = "Candidate file failed validation:\n" + "\n".join(f"  - {v}" for v in violations)
        raise ValueError(msg)
