"""CandidateRunner — translate a CandidateConfig into a deployed Modal class
and execute the train prompt set against it.

NOT YET IMPLEMENTED. Build plan:

1. Generate parameterized Python source for `class_generate_cand.py` from a
   CandidateConfig:
     - app name = f"sdxl-auto-h100-cand-{config.candidate_id}"
     - GPU = H100 (locked)
     - image = base + any extra deps the config requires
       (e.g. xformers, flash-attn, stable-fast)
     - @modal.enter() body parameterized by config fields:
         * scheduler swap via `pipeline.scheduler = <SchedulerClass>.from_config(...)`
         * VAE swap via AutoencoderKL.from_pretrained(config.vae_id)
         * precision via torch_dtype + .to(dtype=...)
         * attention backend via per-backend setup
         * channels_last toggles
         * fuse_qkv toggle
         * compile target/mode/fullgraph
         * cuda_graph capture wrapper
         * Tier C: `pre_init_code` and `post_init_code` pasted verbatim
2. `modal deploy` the generated module under the unique app name.
3. Wait for snapshot bake (first call triggers it).
4. Use `modal.Cls.from_name(app_name, "SDXLGenerator").generate.remote(...)`
   for each (prompt, seed) pair. Time each call.
5. (Optional) After scoring, `modal app stop <app_name>` to free the deployed
   slot. Keep the snapshot in case we want to revisit.
6. Charge the budget (compute + driver overhead).
7. Return CandidateRunResult with images + timings.

Open design questions to resolve before building:
- Source-generation strategy: jinja2 template vs. AST manipulation vs. f-string?
  (lean: jinja2 — readable, easy to debug, can diff candidates)
- Concurrent candidates: only one container per candidate at a time, but multiple
  candidates can deploy/run in parallel as separate apps. (Defer.)
- Failure detection: timeouts, OOM, NaN — how do we surface these as
  failure_tag values without parsing arbitrary stack traces?
- Cleanup policy: how many candidate snapshots to keep before pruning?
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from harness.types import CandidateConfig


@dataclass
class CandidateRunResult:
    """Raw output from running a candidate; consumed by the scorer + frontier."""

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
    """Run a candidate config on the (prompt, seed) train set.

    Not yet implemented — see module docstring for the build plan.
    """
    raise NotImplementedError(
        "CandidateRunner is the next major build target. See harness/runner.py docstring."
    )


def estimate_cost(config: CandidateConfig, num_train_pairs: int) -> float:
    """Heuristic: how much will running this candidate cost?

    Used by the agent's `cost_estimate` field to enforce cheap-first ordering.
    """
    H100_HOURLY = 3.0
    BAKE_OVERHEAD_S = 60.0  # snapshot bake on H100, approximate
    PER_INFERENCE_S = 5.0   # warm latency + container roundtrip

    # Tier C code patches likely require fresh deps and longer image build.
    if config.pre_init_code or config.post_init_code:
        BAKE_OVERHEAD_S += 60.0

    # Compile modes add to bake time.
    if config.compile_mode == "max-autotune":
        BAKE_OVERHEAD_S += 90.0
    elif config.compile_mode == "reduce-overhead":
        BAKE_OVERHEAD_S += 30.0

    total_seconds = BAKE_OVERHEAD_S + (PER_INFERENCE_S * num_train_pairs)
    return (H100_HOURLY / 3600.0) * total_seconds
