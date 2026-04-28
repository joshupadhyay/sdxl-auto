"""CandidateRunner — full lifecycle for one candidate file.

Build plan:

  1. Validate file_content via harness.validator
  2. Write to harness/candidates/cand_{id}.py
  3. `modal deploy harness/candidates/cand_{id}.py`
  4. Wait for first call → snapshot bake on H100 (~60s)
  5. Run all (prompt, seed) pairs via Cls.from_name(...).generate.remote(...)
     - Time each call
     - Collect image bytes
  6. (Optional) judge the images via harness.judge
  7. (Optional) `modal app stop sdxl-auto-h100-cand-{id}` to free the slot
  8. Return CandidateResult with images, latencies, judge results, status

Async/parallel design:
  - `run_candidate_async` returns awaitable so 4 candidates can run via
    `asyncio.gather`. Each candidate's deploy + bake happens independently
    on Modal's side; the local Python is just orchestrating.
  - Modal deploys are blocking-but-fast (~1s); the bake is what takes ~60s.
  - The judge calls (Tier 2) should be done outside this module — typically
    after a batch of candidates has all returned, or in parallel via asyncio.

Open implementation choices:
  - Source generation: not needed since the agent writes the full file.
  - Failure detection: parse Modal stack traces? Time out on long deploys?
  - Cleanup: delete file? keep for diff inspection? (Lean: keep.)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

from harness.types import CandidateConfig, CandidateResult

REPO_ROOT = Path(__file__).resolve().parent.parent
CANDIDATES_DIR = REPO_ROOT / "harness" / "candidates"


@dataclass
class CandidateRunResult:
    """Raw output of running a candidate (no judge yet). Populated by run_candidate.

    The agent loop combines this with judge results to produce the final
    CandidateResult."""

    images: list[bytes]
    prompts: list[str]
    seeds: list[int]
    latency_per_call: list[float]
    latency_mean: float
    latency_stdev: float
    deploy_time_s: float
    teardown_time_s: float
    cost_estimate_usd: float
    failure_tag: str | None = None
    failure_message: str | None = None


def run_candidate(
    config: CandidateConfig,
    prompts: list[str],
    seeds: list[int],
    *,
    teardown_after: bool = True,
) -> CandidateRunResult:
    """Synchronous version. Validates, deploys, runs, optionally tears down.

    Not yet implemented — see module docstring."""
    raise NotImplementedError(
        "run_candidate is the next major build target. See harness/runner.py docstring."
    )


async def run_candidate_async(
    config: CandidateConfig,
    prompts: list[str],
    seeds: list[int],
    *,
    teardown_after: bool = True,
) -> CandidateRunResult:
    """Async version. Used by the orchestrator's batch dispatch via asyncio.gather.

    Not yet implemented."""
    raise NotImplementedError(
        "run_candidate_async — implementation depends on Modal's async API integration."
    )


async def run_batch(
    configs: list[CandidateConfig],
    prompts: list[str],
    seeds: list[int],
    *,
    teardown_after: bool = True,
) -> list[CandidateRunResult]:
    """Run a batch of candidates in parallel. Used by the orchestrator's iteration loop."""
    return await asyncio.gather(
        *[run_candidate_async(c, prompts, seeds, teardown_after=teardown_after) for c in configs]
    )


def estimate_cost(config: CandidateConfig, num_train_pairs: int) -> float:
    """Heuristic: how much will running this candidate cost?

    Used by the agent's cheap-first ordering. The agent reads this before
    proposing expensive changes so it stays inside its budget."""
    H100_HOURLY = 3.0
    BAKE_OVERHEAD_S = 60.0  # snapshot bake on H100, approximate
    PER_INFERENCE_S = 5.0  # warm latency + container roundtrip

    # Heuristics: detect potentially-expensive Python in the file_content.
    if "torch.compile" in config.file_content and "max-autotune" in config.file_content:
        BAKE_OVERHEAD_S += 90.0
    elif "torch.compile" in config.file_content:
        BAKE_OVERHEAD_S += 30.0

    if "stable-fast" in config.file_content or "tensorrt" in config.file_content.lower():
        BAKE_OVERHEAD_S += 60.0  # likely needs extra dep install

    total_seconds = BAKE_OVERHEAD_S + (PER_INFERENCE_S * num_train_pairs)
    return (H100_HOURLY / 3600.0) * total_seconds
