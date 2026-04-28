"""Shared types for the autoresearch harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

JudgeVerdict = Literal["PASS", "FAIL", "BORDERLINE"]
CandidateStatus = Literal["accepted", "rejected_slow", "rejected_quality", "error"]


@dataclass
class CandidateConfig:
    """A single optimization candidate.

    The agent fills these fields. Tier A fields are runtime-only (no rebake);
    Tier B fields are baked into the snapshot; Tier C fields are arbitrary
    Python pasted into the @modal.enter() lifecycle.
    """

    candidate_id: str
    description: str

    # Tier A — runtime knobs (no snapshot rebake)
    num_steps: int = 50
    guidance_scale: float = 7.5

    # Tier B — snapshot config (rebake on change)
    scheduler: str = "DDPMScheduler"
    scheduler_kwargs: dict = field(default_factory=dict)
    vae_id: str = "madebyollin/sdxl-vae-fp16-fix"
    precision: Literal["fp16", "bf16", "fp8"] = "fp16"
    attention_backend: Literal["sdpa", "xformers", "flash2", "flash3"] = "sdpa"
    fuse_qkv: bool = True
    channels_last_unet: bool = True
    channels_last_vae: bool = True
    tf32: bool = True
    cudnn_benchmark: bool = True
    compile_mode: str | None = None  # None | reduce-overhead | max-autotune | default
    compile_fullgraph: bool = False
    compile_target: Literal[
        "none", "unet", "regional_blocks", "full_pipeline", "vae_decoder"
    ] = "none"
    cuda_graph: bool = False

    # Tier C — code patches (optional, for novel things)
    pre_init_code: str | None = None
    post_init_code: str | None = None


@dataclass
class JudgeResult:
    """Verdict from a single Tier 2 judge call."""

    verdict: JudgeVerdict
    score: float  # 0–5, mean of rubric metrics
    critique: str
    rubric: dict[str, float]
    raw_response: str  # for debugging


@dataclass
class CandidateResult:
    """Full result of running a candidate against the train prompt set."""

    candidate: CandidateConfig
    images: list[bytes] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    seeds: list[int] = field(default_factory=list)
    latency_per_call: list[float] = field(default_factory=list)
    latency_mean: float = 0.0
    latency_stdev: float = 0.0
    judge_results: list[JudgeResult] = field(default_factory=list)
    judge_pass_rate: float = 0.0
    judge_mean_score: float = 0.0
    cost_usd: float = 0.0
    status: CandidateStatus = "error"
    failure_tag: str | None = None
    failure_critique: str | None = None
