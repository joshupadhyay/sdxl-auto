"""Pareto frontier manager — persists accepted candidates to data/frontier.json.

The frontier is the set of candidates that are NOT Pareto-dominated on
(latency_mean, judge_mean_score). The agent reads this to decide what to
mutate; the harness writes when a candidate passes Tier 2.

Image bytes are NOT persisted to JSON — only paths to the local cache.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from harness.types import CandidateConfig, CandidateResult, JudgeResult

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTIER_PATH = REPO_ROOT / "data" / "frontier.json"
RESULTS_LOG_PATH = REPO_ROOT / "data" / "results.jsonl"


def is_dominated(candidate: CandidateResult, frontier: list[CandidateResult]) -> bool:
    """A candidate is dominated if there's a frontier point with
    latency ≤ candidate's AND judge_score ≥ candidate's,
    with at least one strict inequality."""
    for point in frontier:
        if (
            point.latency_mean <= candidate.latency_mean
            and point.judge_mean_score >= candidate.judge_mean_score
            and (
                point.latency_mean < candidate.latency_mean
                or point.judge_mean_score > candidate.judge_mean_score
            )
        ):
            return True
    return False


def update_frontier(
    candidate: CandidateResult, frontier: list[CandidateResult]
) -> list[CandidateResult]:
    """Add candidate to frontier (if not dominated); remove any points it dominates."""
    if is_dominated(candidate, frontier):
        return frontier
    new_frontier = [
        p
        for p in frontier
        if not (
            candidate.latency_mean <= p.latency_mean
            and candidate.judge_mean_score >= p.judge_mean_score
            and (
                candidate.latency_mean < p.latency_mean
                or candidate.judge_mean_score > p.judge_mean_score
            )
        )
    ]
    new_frontier.append(candidate)
    return new_frontier


def _candidate_to_serializable(c: CandidateResult) -> dict:
    """Drop image bytes, keep everything else. Caller persists images separately."""
    d = asdict(c)
    d.pop("images", None)
    return d


def _serializable_to_candidate(d: dict) -> CandidateResult:
    """Inverse of _candidate_to_serializable. Images stay empty (load from disk if needed)."""
    config = CandidateConfig(**d["candidate"])
    judge_results = [JudgeResult(**jr) for jr in d.get("judge_results", [])]
    return CandidateResult(
        candidate=config,
        images=[],
        prompts=d.get("prompts", []),
        seeds=d.get("seeds", []),
        latency_per_call=d.get("latency_per_call", []),
        latency_mean=d.get("latency_mean", 0.0),
        latency_stdev=d.get("latency_stdev", 0.0),
        judge_results=judge_results,
        judge_pass_rate=d.get("judge_pass_rate", 0.0),
        judge_mean_score=d.get("judge_mean_score", 0.0),
        cost_usd=d.get("cost_usd", 0.0),
        status=d.get("status", "error"),
        failure_tag=d.get("failure_tag"),
        failure_critique=d.get("failure_critique"),
    )


def load_frontier() -> list[CandidateResult]:
    if not FRONTIER_PATH.exists():
        return []
    raw = json.loads(FRONTIER_PATH.read_text())
    return [_serializable_to_candidate(d) for d in raw]


def save_frontier(frontier: list[CandidateResult]) -> None:
    FRONTIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    FRONTIER_PATH.write_text(
        json.dumps(
            [_candidate_to_serializable(c) for c in frontier],
            indent=2,
        )
    )


def append_result(candidate: CandidateResult) -> None:
    """Append every candidate (accepted or rejected) to the results log for replay."""
    RESULTS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_LOG_PATH.open("a") as f:
        f.write(json.dumps(_candidate_to_serializable(candidate)) + "\n")


def summary(frontier: list[CandidateResult]) -> str:
    if not frontier:
        return "Frontier is empty."
    lines = [f"Pareto frontier: {len(frontier)} points"]
    sorted_by_latency = sorted(frontier, key=lambda c: c.latency_mean)
    for c in sorted_by_latency:
        lines.append(
            f"  {c.candidate.candidate_id:20s}  "
            f"latency={c.latency_mean:5.2f}s  "
            f"judge={c.judge_mean_score:.2f}/5  "
            f"({c.candidate.description})"
        )
    return "\n".join(lines)
