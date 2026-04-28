# Hopper-Style Image Gen + Autoresearch

## Goal

Generate Edward Hopper style images faster than the existing hopper-gen pipeline, using autoresearch to find optimizations on top of SDXL + Hopper LoRA.

## Progress log

**2026-04-28 — H100 baseline established and 60 reference images rendered.**

Setup steps completed (cross-references the "Baseline setup" section below):

- ✅ **Step 1 — A10G → H100.** Ported `hopper-gen/scripts/` to `sdxl-auto/scripts/`. All 6 Modal app names renamed to `sdxl-auto-h100-*` to avoid collision with production.
- ✅ **Step 2 — Snapshot rebake.** Deployed `sdxl-auto-h100-generate`; snapshot baked on first call (78.7s), warm latency steady at **~3.75s** thereafter.
- ✅ **Step 3 — Eval stack locked.** torch 2.11.0, diffusers 0.37.1, peft 0.19.1, transformers 5.6.2, fp16 precision, DDPM scheduler, fp16-fix VAE, `fuse_qkv_projections`, `channels_last`. Determinism verified (bit-identical PNGs at same seed).
- 🟡 **Step 4 — Eval prompt sets defined (60 written, train/holdout split TBD).** `data/prompts.json` — 60 prompts across 14 categories: nature (4), landscape (5), city (5), cars (4), biking (3), schools (4), roads (4), bus_stop (4), bars (4), opera_house (4), beach (4), nighttime (5), park (4), vista (6). All seeded at 42.
- ✅ **Step 5 — Baselines rendered on locked stack.** `scripts/seed_h100_baselines.py` ran all 60 prompts (auto-prefixing `"hopper style painting, "`) and uploaded PNGs to volume `hopper-training-data` under `h100/<id>.png`. 3 samples kept locally at `outputs/h100_samples/`. Mean per-prompt time 6.1s wall clock (single container, sequential).
- ❌ **Step 6 — Calibration anchors not yet labeled.**
- ❌ **Step 7 — Judge model not yet locked.**
- ❌ **Step 8 — Skills not yet encoded; tools not wired.**

**Spend so far:** ~$0.60. Budget remaining: ~$79 of $80 target.

**Next up:** Tier 1 + Tier 2 eval harness, calibration, then the agent loop.

## End-to-end flow

```mermaid
flowchart TD
    Start([Start]) --> S1

    subgraph Setup["Setup — done once, in dependency order"]
        direction TB
        S1[1. Move pipeline A10G → H100] --> S2[2. Lock stack<br/>torch / diffusers / precision / VAE / scheduler]
        S2 --> S3[3. Re-bake Modal snapshot]
        S3 --> S4[4. Define eval sets<br/>~10 train + ~40 holdout prompts × seeds]
        S4 --> S5[5. Render baseline images on locked stack]
        S5 --> S6[6. Hand-label ~30 calibration anchors]
        S6 --> S7[7. Lock judge model<br/>verify >85% agreement on anchors]
        S7 --> S8[8. Encode skills + wire tools]
    end

    Setup --> Loop

    subgraph Loop["Autoresearch loop — runs until budget exhausted"]
        direction TB
        L1[Agent reads Pareto frontier<br/>+ failure tags from prior candidates]
        L1 --> L2[Propose candidate<br/>with cost_estimate]
        L2 --> L3[Branch sandbox<br/>or rebuild snapshot if expensive]
        L3 --> L4[Run benchmark on train seeds<br/>→ latency, outputs]
        L4 --> T1

        subgraph Eval["Two-tier eval"]
            direction TB
            T1[Tier 1: slop filter<br/>LPIPS/DreamSim vs baseline<br/>lenient threshold]
            T1 --> T1Q{pass?}
            T1Q -- no --> Reject[Reject + tag failure<br/>style_drift / color_shift / oom / etc.]
            T1Q -- yes --> T2[Tier 2: Hopper expert judge<br/>references + rubric + pairwise<br/>~$0.10/candidate]
            T2 --> T2Q{judge passes<br/>and Pareto-dominates?}
            T2Q -- no --> Reject
            T2Q -- yes --> Promote[Add to Pareto frontier]
        end

        Reject -.->|critique feeds next proposal| L1
        Promote -.-> L1
    end

    Loop --> Validate

    subgraph Validate["Final validation — Pareto candidates only"]
        direction TB
        V1[Run frontier candidates on<br/>40 holdout prompts agent never saw]
        V1 --> V2{Generalize<br/>off train set?}
        V2 -- no --> Drop[Drop from frontier<br/>caught eval-set overfitting]
        V2 -- yes --> Keep[Confirmed Pareto point<br/>ship-able config]
    end

    Validate --> End([Output:<br/>Pareto frontier of<br/>latency vs Hopper-fidelity])
```

Three phases, each gating the next: setup builds a trustworthy reference, the loop searches against it, and holdout validation catches eval-set overfitting before any candidate is declared a win.

## Reference baselines

Two different baselines that are easy to conflate but play different roles:

**Speed baseline:** SDXL + Hopper LoRA on H100, deployed as Modal app `sdxl-auto-h100-generate`. **Measured: 3.75s warm**, 78.7s first call (cold + snapshot bake). The number to beat. See "Baseline measurements" below.

**Quality baseline:** "valid Hopper-style image of the given prompt." **Not** "the existing pipeline's output at that seed." A faster candidate that produces a *different* but *equally Hopper* image is a win, not a failure. Quality is judged by an LLM judge prompted as a Hopper specialist (Tier 2 of the eval, below).

This is a deliberate shift from strict pixel-preservation to style-fidelity. Strict preservation is easier to hill-climb but rejects genuinely good optimizations that produce different-looking-but-still-Hopper outputs. Style fidelity is harder to evaluate but matches what I actually care about.

**SDXL is fixed.** No base-model swaps, no LoRA retraining. The agent operates on the same substrate I already optimized by hand, so I can directly compare what it found vs what I found.

## Baseline measurements

Measured 2026-04-28, immediately after porting `hopper-gen/scripts/` to `sdxl-auto/scripts/` on H100. No autoresearch optimizations yet — this is the substrate the agent will hill-climb against.

### Stack (locked for the run)

- **GPU:** H100 (Modal)
- **App:** `sdxl-auto-h100-generate` (parallel to production `Optimized-Generate-Hopper`)
- **torch:** 2.11.0 (pinned `>=2.4.0`; Modal resolved latest)
- **diffusers:** 0.37.1
- **peft:** 0.19.1
- **transformers:** 5.6.2
- **Precision:** fp16
- **Optimizations baked into snapshot:** TF32, `channels_last`, `fuse_qkv_projections`, snapshot-baked LoRA
- **LoRA:** v1 adapter from shared `hopper-training-data` volume (read-only access, prod untouched)

### Latency (50 steps, 1024², seed=42, prompt="hopper style empty diner interior at dawn")

| Phase | H100 (this port) | A10G (historical, existing prod) |
|---|---|---|
| First call (cold + snapshot bake) | 78.7s | ~31s (already-baked) |
| Warm | **3.75s** | ~14s |
| Per-step throughput | ~17 it/s | ~3 it/s |

H100 first-call includes the one-time snapshot bake itself; subsequent cold restarts (after container scale-down) restore from the baked snapshot and should be much faster — to be verified via `benchmark_inference.py`.

### Determinism confirmed

Two back-to-back calls with the same prompt + seed produced **bit-identical** PNG outputs (sha256 `f83156...c67ebe8`). The locked stack reproduces deterministically — exactly what the eval harness needs to render baselines once and compare candidates against them at fixed seeds.

### Implications for autoresearch

- The **speed baseline to beat** is H100 warm = **3.75s** (not A10G 14s).
- This is *before* any of the knobs the agent will explore (compile strategies, attention backends, fp8 on Hopper, scheduler swaps, VAE alternatives). Headroom remains.
- 3.75s approaches the floor where wall-clock variance from container scheduling matters; benchmarks should report mean + stdev across N runs.

## Plan

### 1. Define eval prompt sets

Standard train/holdout split to avoid eval-set overfitting (the agent finding optimizations that work on the eval prompts but break on others).

- **Train set:** ~10 (prompt, seed) pairs the agent sees and optimizes against. Stratified across the prompt distribution I care about (interiors, exteriors, day/night, varied subjects).
- **Holdout set:** ~40 (prompt, seed) pairs the agent never sees during search. Same stratification, completely disjoint prompts. Run only on Pareto-frontier candidates as a final validation gate.
- (Optional) Cache existing-pipeline outputs at train seeds — useful as visual references for the judge's pairwise mode, but not as a literal target to match.

### 2. Candidate space (SDXL + Hopper LoRA, fixed)

The substrate is fixed: same SDXL base, same Hopper LoRA. **No retraining, no base-model swaps.** Everything else is fair game — the agent can modify any software-level component of the inference stack.

Examples of what's in scope (non-exhaustive):

- Attention backends (flash-attn-3, SDPA variants, xformers)
- Scheduler swaps (DPM++ 2M, Euler, others — same step count, less work per step)
- Step count reduction (further below 35 if combined with quality preservation)
- Precision below fp16 (bf16, fp8 on H100, int8 W-only)
- VAE swaps (TAESDXL, alternative fp16-fix variants) — decode is a chunky tail
- Compile strategies (`torch.compile` modes, regional vs. fullgraph, stable-fast, oneflow, TensorRT)
- CUDA graph capture once warm
- Memory format (`channels_last`, etc.)
- Attention slicing / tiling configs
- LoRA fold-into-base before compile

**What I've already tried (informational, not prescriptive):** step reduction (50→35 worked), `fuse_qkv_projections`, `channels_last`, tf32, snapshot-baked LoRA, regional `torch.compile` (disabled — recompile-on-LoRA load killed cold start).

The agent is welcome to revisit any of these — especially in new combinations or under different conditions (e.g., maybe a different `torch.compile` mode avoids the LoRA-recompile issue, maybe `fuse_qkv` interacts differently with fp8 attention). The `already_tried` skill exposes the configs and results so the agent can build on them, not avoid them.

### 3. Apply autoresearch

Run an autonomous optimization loop over the candidate space.

**Goal:** minimize generation time without compromising Hopper-style fidelity (judged by Tier 2) and without overfitting to the train set (caught by holdout validation).

**Comparison framing:** I already optimized this pipeline by hand. The agent's job is to find Pareto improvements I didn't. Direct A/B between manual and agent effort.

## Baseline setup (one-time, before autoresearch starts)

The "baseline" isn't just "what the existing pipeline does today." It's a fully specified, reproducible reference frozen on the same hardware/stack the agent will use to evaluate candidates. Every step below is needed before autoresearch can produce trustworthy results.

### Setup steps & rationale

**1. Move from A10G → H100**

- Today: A10G (24GB, Ampere, no fp8, no flash-attn-3)
- Target: H100 (80GB, Hopper, native fp8, flash-attn-3, higher memory bandwidth)
- **Why:** The most interesting modern SDXL optimizations (fp8 attention, flash-attn-3, larger compile graphs, CUDA-graph capture) require H100. Sticking with A10G would foreclose half the candidate space before the agent even starts — and we'd be running autoresearch on a deliberately-handicapped substrate. H100 spot is ~$3/hr vs A10G ~$1/hr, but H100 candidates are ~3x faster, so $/candidate is similar.

**2. Re-bake the Modal snapshot for H100**

- Pre-warmed snapshot containing: hopper-gen repo + locked deps + LoRA baked in + benchmark/eval tools + cached baseline outputs
- **Why:** Branching from a snapshot is the difference between $0.10/candidate and $0.50/candidate. Modal/Browserbase pattern: pay setup cost once, branch cheaply per candidate.

**3. Lock the eval stack**

- Pin: H100 GPU type, `torch` version, `diffusers` version, precision (fp16), attention backend (default SDPA), VAE (madebyollin fp16-fix), scheduler (DDPM), step count (35).
- **Why:** SDXL determinism is conditional on the *entire* stack. If anything in the stack varies between baseline-rendering and candidate-evaluation, every candidate will appear to drift hugely just from environmental mismatch. Lock once, write the lockfile to the snapshot.

**4. Define eval prompt sets**

- ~10 train (prompt, seed) pairs the agent sees during search
- ~40 holdout (prompt, seed) pairs only used for final validation
- Stratified: interiors / exteriors / day / night / varied subjects (people, architecture, vehicles, landscapes)
- **Why:** Eval-set overfitting is the #1 documented failure mode in distillation literature (DrawBench, PartiPrompts, HEIM). Without holdout, the agent will find candidates that work for our 10 prompts and silently break for everything else.

**5. Render baseline images on the locked H100 stack**

- Run the existing pipeline at every train + holdout (prompt, seed) pair, on the locked stack from step 3
- Cache forever — these become "the baseline" for the rest of the project
- **Why:** This is what makes LPIPS-to-baseline a meaningful slop-filter signal. Render anywhere else and the metric measures hardware drift, not optimization drift.

**6. Hand-label calibration anchors**

- ~30 pairs `(image_a, image_b, "more_hopper" / "less_hopper" / "same")`
- Cover varied prompts and varied perturbation types
- **Why:** The Tier 2 judge is the load-bearing quality signal. Without confirming it agrees with my taste on a held-out anchor set (>85% target), every "win" the agent reports is indistinguishable from noise.

**7. Lock the judge model**

- Pick one (GPT-4o / GPT-5.2 / Claude Opus 4.7) and use for the entire run
- **Why:** Calibration anchors are model-specific. Switching judge mid-run invalidates the calibration; you'd have to relabel.

**8. Encode initial skills**

- `sdxl_inference_knobs`, `already_tried`, `how_to_run_benchmark`, `how_to_score_candidate`, `common_failures`, `debugging_playbook`
- **Why:** Guided autonomy. Too few skills → agent burns budget rediscovering torch.compile exists. Too many → agent executes my mental model and finds nothing new. These six encode "what's tried + how to run it" while leaving "what to combine + how to debug" to the agent.

### Workflow (in order — each step depends on the previous)

1. Move hopper-gen to H100. Verify it still produces Hopper-style outputs. Measure new latency. **This is the new speed baseline.**
2. Lock the H100 stack (torch / diffusers / precision / attention backend / VAE / scheduler).
3. Re-bake Modal snapshot from the locked stack.
4. Define train and holdout prompt sets.
5. Render baseline images at all train + holdout pairs from the snapshot. **These are now "the baseline."**
6. Hand-label ~30 calibration anchors against the cached baselines.
7. Confirm judge agreement on anchors > 85%. If not, adjust judge prompt or pick a different model. Re-label and re-confirm if model changes.
8. Encode skills, wire up tools (read/write/edit, run_benchmark, score, view_pareto, remaining_budget, exa_search).
9. Start autoresearch.

The agent never starts until steps 1–8 are done. Skipping any of them produces results you can't trust.

## Agent design: guided autonomy

Not tabula rasa, not a scripted pipeline. The agent gets skills (encoded domain knowledge) + web search (for things I haven't encoded), and decides for itself *which* candidates to try, *how* to combine knobs, *how* to debug failures, *what* to try when stuck.

### Skills (loaded on demand)

- **`sdxl_inference_knobs`** — every documented optimization knob in diffusers + SDXL: attention backends, schedulers, compile modes, precision options, VAE alternatives. One-line description + rough cost-of-use per knob.
- **`already_tried`** — registry of configs I've explored, with results. Informational, not prescriptive: the agent can revisit any of them, especially in combination with new ideas. The point is "build on what's known," not "avoid this list."
- **`how_to_run_benchmark`** — clean latency measurement procedure (warmup, N runs, cold/warm/restore semantics).
- **`how_to_score_candidate`** — the eval harness call signature; how to interpret LPIPS / DreamSim / classifier / 4o judge outputs.
- **`common_failures`** — known failure modes with hints: recompile blowup on LoRA mutation, OOM with fullgraph compile, NaN with bf16 attention, etc.
- **`debugging_playbook`** — order of operations when a candidate fails.

### Tools

- `read / write / edit` (filesystem)
- `run_benchmark(config) → {latency, outputs}`
- `score(outputs) → {lpips, dreamsim, style, judge_pref}`
- `view_pareto()`
- `remaining_budget()`
- **`exa_search(query)`** — web search via Exa. Lets the agent research techniques I haven't encoded (latest distillation papers, kernel libraries, GitHub issues with workarounds, etc.). This is the autonomy lever — without it, the agent is recombining things I already know about; with it, it can surface things I haven't seen.
- `skill(name)` — load a skill into context

### What the agent does NOT get

- A linear recipe / checklist
- Hardcoded heuristics about what to try first
- Permission to silently rebuild snapshots without budget accounting

## Evaluation

The eval problem is "is the candidate producing valid Hopper-style images at production-comparable speed?" — not "does the candidate pixel-match the existing pipeline's output." A faster pipeline that produces *different* but *equally Hopper* images is a win.

Two-tier eval. Tier 1 is a cheap deterministic perimeter that drops obvious garbage. Tier 2 is the actual quality signal.

### Tier 1 — slop filter (deterministic, lenient)

Cheap deterministic checks so we don't waste a judge call on broken candidates:

- **LPIPS or DreamSim** vs a known-good Hopper output, **lenient threshold** (e.g., < 0.5). Catches NaN, black images, garbled output, "totally different scene."
- **Pixel sanity:** mean/variance bounds (catches pure noise, pure black, pure white).
- **Optional:** small Hopper-style binary classifier as an additional perimeter gate.

These metrics are **not** the primary signal — they're a perimeter. Their job is "drop garbage cheaply," not "judge quality."

### Tier 2 — Hopper expert judge (LLM, primary signal)

GPT-4o (or equivalent), prompted to be a Hopper specialist.

System prompt seeded with:
- 5–10 reference Hopper paintings inline (*Nighthawks*, *Office at Night*, *Gas*, *Early Sunday Morning*, *Automat*, *Rooms by the Sea*, etc.) so the judge has visual anchors.
- Literature on Hopper's style: cinematic light, geometric simplification, the muted-but-saturated palette, hard architectural shadows, deliberately flat figure rendering, particular motifs.
- Structured rubric returning 0–5 scores per axis: light/shadow geometry, palette, compositional flatness, figure rendering, overall vibes. Plus a narrative critique.

Robustness techniques (handle judge non-determinism):
- **Pairwise comparison** when possible: show baseline-pipeline output + candidate output; ask which is more Hopper.
- **Position randomize** across calls.
- **Majority vote of 3** calls per candidate.
- **`temperature=0`**, structured JSON output, fixed system prompt.
- **Grid layout:** show all train-set seed outputs in one image grid → one judge call per candidate (~$0.10), not one per seed.

The narrative critique matters as much as the score — it's what the agent reads when a candidate fails so it can debug what its last optimization broke.

### Calibration

~30 hand-labeled pairs `(image_a, image_b, "more_hopper" / "less_hopper" / "same")` covering varied prompts and varied perturbation types.

Used to:

1. **Confirm judge agreement** with my taste before trusting it. Target: >85% agreement on the anchor set. If it doesn't clear that bar, the harness is broken — adjust prompt, switch judge model, or reframe.
2. **Tune Tier 1 thresholds** lenient enough to never reject a calibration "more_hopper" image.
3. **Re-score periodically** to detect judge drift (model versions change silently).

This is more anchors than I'd want for a deterministic-primary signal because the judge is now load-bearing. Cheap insurance.

### Failure tags

When the judge rejects a candidate, the structured critique includes one or more of: `style_drift`, `composition_changed`, `color_shift`, `texture_smoothed`, `figure_distorted`, `artifacting`, `oom`, `recompile_blowup`. Tag frequencies become signal for the agent to diagnose what its last optimization broke.

### Harness pattern

OpenAI cookbook's TestCase / ModelRun / Grader / evaluate skeleton. Adapt:
- `TestCase` carries `(prompt, seed, category)` — no `baseline_path`, since we're not pixel-matching.
- Graders: `Tier1SlopGrader`, `HopperJudgeGrader`.
- `evaluate()` runs Tier 1 first, only invokes Tier 2 if Tier 1 passes.

### Literature

Eval-set overfitting and prompt-distribution coverage are well-studied. Useful references:

- **DrawBench** (Saharia et al. 2022, Imagen paper) — diverse benchmark across 11 categories.
- **PartiPrompts** (Yu et al. 2022) — 1,600+ prompts spanning capabilities.
- **HEIM** / Holistic Evaluation of Image Models (Lee et al. 2023) — argues for multi-axis evaluation.
- **GenEval** (Ghosh et al. 2023) — compositional eval prompts.
- **LCM, DMD, SDXL-Lightning, Hyper-SD** distillation papers — all evaluate on thousands of held-out prompts and explicitly call out small-eval-set overfitting.

For Hopper specifically: source reference images from public-domain Whitney / Art Institute collections; pull stylistic-dimension descriptions from a small set of art-history sources to seed the judge prompt.

## Budget: $80 target, $100 ceiling

Sized to give the agent room to actually *experiment* — propose a candidate, watch it fail, debug, try a variant, iterate. At $30 it's a sprint; at $80–100 it's a multi-day exploration with breathing room.

Goal: ≥1 Pareto-improving candidate the agent found that I wouldn't have tried by hand. Stretch goal: a frontier with multiple non-trivial wins.

| Cost driver | Estimate |
|---|---|
| Cheap candidates (runtime knobs, ~150) @ $0.10 each | ~$15 |
| Expensive candidates (snapshot rebuild, ~30) @ $0.75 each | ~$22 |
| Cold-start measurement on top survivors | ~$5 |
| 4o judge (per-candidate, grid of seeds, ~150 calls @ $0.10) | ~$15 |
| Agent driver tokens (longer session) | ~$10 |
| Exa search calls | ~$5 |
| Setup (snapshot bake, eval prompt sets, anchor labeling) | ~$3 |
| Buffer | ~$5 |
| **Total** | **~$80** |

H100 spot ~$3/hr; cheap candidate ~2–3 min; rebuild candidate ~10–15 min. Hard ceiling: $100. Agent gets `remaining_budget()` tool and stops at the ceiling.

**Cheap-first search policy:** agent must exhaust runtime-knob space before any candidate that mutates the snapshot. Encode as system-prompt rule + `cost_estimate` field per candidate.

**Why this size matters:** at $30 the agent gets ~one shot per hypothesis. At $80–100 it can fail, debug, retry — which is closer to how research actually works and where the agent's value-add over a grid search shows up.

## Open decisions (not yet made)

1. **Agent architecture:** single-agent ReAct loop (Claude Code or OpenAI Agents SDK) vs orchestrator + subagent pool (Modal-style). Lean: single-agent for v1 — parallelism win is small when each candidate is 5–10 min.
2. **Snapshot rebuild scope:** can the agent rebuild the Modal snapshot itself, or only swap runtime knobs? Lean: yes but rate-limited by budget rule.
3. **Calibration timing:** label anchors pre-launch (recommended — harness untrustworthy until calibrated) or amortized as agent surfaces interesting cases?
4. **Stopping criterion:** fixed budget exhaustion, plateau detection on Pareto frontier, or manual?
5. **Judge model:** GPT-4o, GPT-5.2, Claude Opus 4.7? Pick one and lock it for the run so calibration is meaningful.

## Research still needed

- Concrete autoresearch harness implementation (Modal SDK + OpenAI Agents SDK or Claude Code)
- What runtime knobs are actually tunable on SDXL+LoRA without rebuild (attention backends, scheduler swaps, VAE swaps)
- Skills/playbook format for encoding optimization domain knowledge

## Results

_(To be filled in.)_
