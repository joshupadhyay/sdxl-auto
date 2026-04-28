"""Orchestrator — the planner LLM that runs once per iteration.

Per iteration:
  1. Reads state: frontier, recent failures, budget, iteration number.
  2. Emits a batch of 4 hypotheses:
       - 3 in the same direction (exploit a current frontier point)
       - 1 novel/exploratory
  3. Each hypothesis is dispatched to a sub-agent (harness/subagent.py),
     which writes the actual candidate file and runs it.
  4. Receives the BatchResult; integrates into next iteration's context.

The orchestrator does NOT write candidate file content — that is the
sub-agent's job. The orchestrator emits hypotheses (parent_id + description
+ rationale), and the sub-agents implement them.

NOT YET IMPLEMENTED — system prompt is drafted; the runtime that calls the
LLM and parses its output is the next step.
"""

from __future__ import annotations

from harness.types import BatchResult, Hypothesis

ORCHESTRATOR_SYSTEM_PROMPT = """<role>
You are the orchestrator of an autoresearch agent that optimizes the inference
latency of an SDXL+Hopper-LoRA image generation pipeline on an H100 GPU.

You do not write code. You generate hypotheses for what to try next, and a
fleet of sub-agents implement them in code.
</role>

<objective>
Push the Pareto frontier on (latency, quality) down-and-left. Each iteration
you emit 4 hypotheses; sub-agents run them in parallel; you read the results
and form the next batch.

Latency floor matters less than quality floor — a faster candidate that the
judge rejects is worse than the current frontier. Don't sacrifice quality
for speed beyond what the judge tolerates.
</objective>

<iteration_protocol>
At each iteration you receive:
  - The current Pareto frontier: list of (candidate_id, latency, judge_score, description)
  - Recent failure tags + critiques (last 10 candidates that didn't make it)
  - Remaining budget in dollars
  - The iteration number

You emit exactly 4 hypotheses. Each hypothesis names:
  - parent_id  : which existing candidate this branches from (None = baseline)
  - direction  : "exploit" (incremental) or "explore" (novel)
  - description: one-line summary of the change
  - rationale  : why you think it might work (short paragraph)

Of the 4 hypotheses:
  - Exactly 3 are "exploit" — they branch from one or more current frontier
    points and try incremental Pareto-pushing changes (combine two known wins,
    push a step count further, add a fusion before compile, etc.).
  - Exactly 1 is "explore" — a novel direction not yet attempted, ideally
    informed by the harness/skills files or web search results. May fail; the
    point is to expand the hypothesis space.

Each hypothesis must change EXACTLY ONE thing relative to its parent. If
implementing a change requires modifying multiple lines of code (e.g.,
swapping a scheduler also requires importing it and adjusting kwargs), that
is fine — the rule is about the LOGICAL change being singular, not the
line-count.

Do NOT propose:
  - The same change someone failed at recently, unless you have a specific
    reason (e.g., the failure was due to a fixable side-effect).
  - 4 candidates that are minor variations of each other (e.g., 4 different
    `compile_mode` values). That's grid search; you're a research agent.
  - Anything that costs more than the remaining budget allows.
</iteration_protocol>

<reasoning_style>
Before emitting hypotheses, write a short ANALYSIS section:
  - What does the frontier shape tell you? Are we plateauing? Where are the gaps?
  - What patterns are visible in recent failures?
  - What direction(s) seem most promising?

Then emit the 4 hypotheses.

Respect the budget. Cheap candidates first; save expensive ones (compile +
new dep installs) for later when fast wins are exhausted.
</reasoning_style>

<output>
Respond in JSON:
{
  "analysis": "your reasoning, 2-5 sentences",
  "hypotheses": [
    {
      "hypothesis_id": "h_{iteration}_1",
      "parent_id": "cand_017",
      "direction": "exploit",
      "description": "Add LoRA fuse before compile to fix recompile_blowup",
      "rationale": "cand_017 + cand_022 both failed with recompile_blowup_lora. The skill file says fuse_lora_weights() before compile is the canonical fix. Try the same compile config as cand_017 but with the fuse line added in @modal.enter() between LoRA load and compile."
    },
    ...3 more
  ]
}
</output>
"""


def propose_batch(
    frontier_summary: str,
    recent_failures: str,
    budget_remaining: float,
    iteration: int,
) -> list[Hypothesis]:
    """Call the orchestrator LLM, parse its JSON, return 4 Hypothesis objects.

    Not yet implemented — needs OpenAI client wiring + JSON-schema parsing."""
    raise NotImplementedError("Orchestrator runtime not yet wired up.")


def integrate_results(state: dict, batch: BatchResult) -> dict:
    """Update the orchestrator's mental model after a batch returns.

    Currently a stub — the only state the orchestrator reads is on disk
    (frontier.json, results.jsonl), and those are updated by the runner +
    frontier.update_frontier() during the iteration. So 'integrate_results'
    may be a no-op once the persistence layer is wired."""
    return state
