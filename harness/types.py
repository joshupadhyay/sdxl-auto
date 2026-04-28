"""Shared types for the autoresearch harness.

Design: each candidate is a Python file the agent has freely edited. The runner
validates the file against a forbidden-zone list, deploys it as a fresh Modal
app, runs train prompts, and scores the outputs. There is no enumerated
"knob schema" — the agent has code-level freedom within the forbidden zones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

JudgeVerdict = Literal["PASS", "FAIL", "BORDERLINE"]
CandidateStatus = Literal["accepted", "rejected_slow", "rejected_quality", "validation_failed", "error"]
BatchDirection = Literal["exploit", "explore"]


@dataclass
class Hypothesis:
    """What the orchestrator emits and dispatches to a sub-agent.

    The orchestrator generates 4 of these per iteration: 3 in the same direction
    (exploit a current frontier point) and 1 novel (explore). The sub-agent
    consumes the hypothesis and writes the actual candidate file.
    """

    hypothesis_id: str
    parent_id: str | None  # which candidate to base the change on; None = baseline
    direction: BatchDirection  # exploit | explore
    description: str  # natural-language: what change is being tried
    rationale: str  # natural-language: why the orchestrator thinks this might work


@dataclass
class CandidateConfig:
    """A single candidate. The file_content is a complete Python module; the
    runner deploys it as-is (after validation)."""

    candidate_id: str
    description: str  # one-line summary of the change
    file_content: str  # the full candidate Python file
    parent_id: str | None = None  # lineage; None = derived from baseline
    iteration: int = 0  # which orchestrator batch this came from
    direction: BatchDirection = "exploit"


@dataclass
class JudgeResult:
    """Verdict from a single Tier 2 judge call on one image."""

    verdict: JudgeVerdict
    score: float  # 0–5, mean of rubric metrics
    critique: str
    rubric: dict[str, float]
    raw_response: str  # for debugging


@dataclass
class CandidateResult:
    """Full result of running a candidate against the train prompt set.

    Image bytes are kept in memory only when the result is being passed
    around; persistence drops them and keeps file paths or PNG digests."""

    candidate: CandidateConfig
    images: list[bytes] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    seeds: list[int] = field(default_factory=list)
    latency_per_call: list[float] = field(default_factory=list)
    latency_mean: float = 0.0
    latency_stdev: float = 0.0
    deploy_time_s: float = 0.0
    teardown_time_s: float = 0.0
    judge_results: list[JudgeResult] = field(default_factory=list)
    judge_pass_rate: float = 0.0
    judge_mean_score: float = 0.0
    cost_usd: float = 0.0
    status: CandidateStatus = "error"
    failure_tag: str | None = None
    failure_critique: str | None = None


@dataclass
class BatchResult:
    """Output of one orchestrator iteration: 4 candidates' results.

    The orchestrator reads this on the next iteration to update its mental
    model and propose the next batch."""

    iteration: int
    hypotheses: list[Hypothesis]
    results: list[CandidateResult]  # same length as hypotheses; failures included
