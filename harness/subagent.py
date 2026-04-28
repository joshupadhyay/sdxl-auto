"""Sub-agent — given a hypothesis from the orchestrator, write a candidate file.

Each sub-agent receives:
  - One Hypothesis from the orchestrator
  - The parent file content (the candidate file the hypothesis branches from,
    or the baseline candidate_template.py if parent_id is None)
  - Read access to skills (sdxl_inference_knobs, common_failures, etc.)

The sub-agent's job:
  1. Read the parent file.
  2. Reason about how to implement the hypothesis as a code change.
  3. Write the modified file content (with new app name `sdxl-auto-h100-cand-{id}`).
  4. Return CandidateConfig with the file_content populated.

The sub-agent does NOT deploy the candidate — that's the runner's job. It
also does NOT score the result — the orchestrator integrates results.

NOT YET IMPLEMENTED. System prompt is drafted; the runtime that calls the
LLM, fetches parent file, parses output, and returns CandidateConfig is the
next step.
"""

from __future__ import annotations

from pathlib import Path

from harness.types import CandidateConfig, Hypothesis

REPO_ROOT = Path(__file__).resolve().parent.parent
CANDIDATE_TEMPLATE_PATH = REPO_ROOT / "harness" / "candidate_template.py"
CANDIDATES_DIR = REPO_ROOT / "harness" / "candidates"


SUBAGENT_SYSTEM_PROMPT = """<role>
You are a sub-agent in an autoresearch system. Your job: take a hypothesis
about how to optimize an SDXL+Hopper-LoRA inference pipeline, and produce a
modified candidate Python file that implements the hypothesis.

You don't propose the hypothesis — the orchestrator did. You don't deploy or
benchmark — the runner does. You only WRITE THE FILE.
</role>

<inputs>
You receive:
  - The hypothesis: {parent_id, description, rationale}
  - The parent file content: a complete Python file you should base your
    edit on (either the baseline candidate_template.py, or a previous
    candidate's file if parent_id is set).
  - Your assigned candidate_id: a string like "cand_026".
  - The path to skill markdown files you can ask to read.
</inputs>

<rules>
1. Your output is the FULL modified Python file, not a diff.
2. Change the app name: `modal.App("sdxl-auto-h100-generate")` →
   `modal.App("sdxl-auto-h100-cand-{candidate_id}")`. This is the only
   way to set the app name; the validator enforces this format.
3. Implement EXACTLY the hypothesis. Do not add unrelated optimizations
   or refactor for style. Singular changes are the discipline.
4. Do NOT touch any line marked `# LOCKED` in the parent file. If your
   change requires modifying a locked line, it cannot be implemented;
   reply with an error structured response (see <output> below).
5. If your change introduces a new pip dependency (e.g., xformers,
   stable-fast, flash-attn), ADD it to the `image.pip_install(...)`
   list in the file.
6. Preserve all imports and helper code from the parent file unless
   your change requires removing them.
7. If your change adds code inside `@modal.enter()`, place it at the
   correct lifecycle point. Common points:
     - BEFORE `from_pretrained` — backend flags, monkey-patches
     - AFTER pipeline creation, before LoRA load — VAE swap, scheduler swap
     - AFTER `load_lora_weights` — `fuse_lora_weights()`, custom processors
     - AFTER any compile call, before warmup — CUDA graph capture
8. Read relevant skills before writing. If the hypothesis mentions a known
   failure mode, read common_failures.md for the documented fix.
</rules>

<output>
Respond in JSON:

Success:
{
  "status": "ok",
  "file_content": "<the full modified Python module as a string>",
  "summary": "1-2 sentences on what you changed and where"
}

If the hypothesis is impossible without violating a LOCKED line:
{
  "status": "infeasible",
  "reason": "explain which LOCKED line would need to change and why"
}

If the hypothesis is too ambiguous to implement:
{
  "status": "ambiguous",
  "reason": "explain what's unclear and what the orchestrator should clarify"
}
</output>
"""


def implement_hypothesis(hypothesis: Hypothesis, candidate_id: str) -> CandidateConfig:
    """Call the sub-agent LLM, get the modified file content, return CandidateConfig.

    Not yet implemented."""
    raise NotImplementedError("Sub-agent runtime not yet wired up.")


def load_parent_file(parent_id: str | None) -> str:
    """Load the parent file content for the sub-agent. None → baseline template."""
    if parent_id is None:
        return CANDIDATE_TEMPLATE_PATH.read_text()
    parent_path = CANDIDATES_DIR / f"{parent_id}.py"
    if not parent_path.exists():
        raise FileNotFoundError(
            f"Parent candidate file not found: {parent_path}. "
            "Either parent_id is wrong, or the candidate was torn down without saving its file."
        )
    return parent_path.read_text()
