# Judge calibration findings — 2026-04-28

First end-to-end use of the Tier 2 LLM judge against the H100 baselines, before
the runner / orchestrator / sub-agent runtimes are built.

## Test setup

- Judge: `harness.judge.judge_image` calling GPT-5.2 via OpenAI Responses API
- 5 baseline images (4 from `outputs/h100_baselines_tmp/`, 1 standalone)
- `include_references=False` — no reference Hopper paintings loaded yet
- Default temperature (not pinned to 0)

## Results

| Scene | Verdict | Mean | Style | Palette | Light | Comp | Prompt |
|---|---|---|---|---|---|---|---|
| `nature_001` (lone birch tree) | BORDERLINE | 2.60 | 2.0 | 3.0 | 3.0 | 3.0 | 2.0 |
| `bars_001` (3 figures at corner diner) | PASS | 4.40 | 4.5 | 4.5 | 4.0 | 4.2 | 4.8 |
| `nighttime_001` (all-night diner glow) | PASS | 3.80 | 4.0 | 4.0 | 4.0 | 3.0 | 4.0 |
| `city_001` (empty Manhattan street) | PASS | 4.00 | 4.0 | 4.0 | 4.0 | 4.0 | 4.0 |
| `diner_dawn_rain` (the validated diner) | PASS | 4.24 | 4.5 | 4.0 | 4.3 | 4.2 | 4.2 |

## Findings

### 1. Judge is well-calibrated for architectural Hopper

Strong-Hopper prompts (Nighthawks-adjacent, Early Sunday Morning-adjacent) score
3.8–4.4 with PASS verdicts and substantive critiques. The judge correctly
recognizes "iconic diner-through-window viewpoint, clear directional light,
crisp window-frame geometry."

### 2. Judge agrees with my visual taste on architectural prompts

The `diner_dawn_rain` image — which I previously validated as "looks Hopper" —
scored 4.24 with PASS. That's strong evidence that judge ≈ user taste in the
LoRA's strong zone.

### 3. Landscape/nature prompts are the LoRA's weak zone

`nature_001` produced impressionistic-leaning output (soft brushwork, dissolved
edges, atmospheric haze). The judge correctly read this as Sisley/Renoir-leaning
rather than Hopper. Score 2.60.

This is mostly the LoRA, not the judge — the Hopper LoRA was trained primarily
on his architectural/figurative work. When extrapolated to nature prompts, it
falls back on generic painterly conventions.

### 4. Per-run variance is small but real

Two runs of `nature_001` produced identical means (2.60) but slightly different
rubric breakdowns (palette 3.5→3.0, comp 2.5→3.0). Verdict shifted FAIL → BORDERLINE
across runs because no metric dropped below 2 the second time. Pinning
`temperature=0` would tighten further.

## Hopper vs. Impressionism — what the judge is detecting

Hopper studied under Robert Henri (Ashcan School), explicitly pushing away from
European impressionism. The cleanest distinguishing markers:

- **Edges:** Hopper insists on hard-edged geometric simplification.
  Impressionism dissolves form into atmosphere.
- **Light:** Hopper uses light as a compositional element (sharp wedges of
  shadow). Impressionism uses light as atmospheric mood (soft glow).
- **Palette:** Hopper's muted-but-saturated American palette (Naples yellow,
  cerulean, brick red). Impressionism's broken-color pastels.
- **Figures:** Hopper renders flat, simplified, often facing-away figures.
  Impressionism uses painterly broken brushwork.
- **Composition:** Hopper has photographic framing with empty negative space.
  Impressionism captures momentary movement.

The summary: **impressionism dissolves form into light; Hopper insists on
form even within light.** The `nature_001` image dissolves the tree into
foliage haze — that's an impressionist treatment, not Hopper.

### Hopper landscape references (worth knowing for the reference set)

Hopper *did* paint landscapes; they're not all urban interiors:

- *Hills, South Truro* (1930) — Cape Cod hills, crisp planes
- *Lighthouse at Two Lights* (1929) — architecture in landscape
- *Cape Cod Evening* (1939) — couple + dog, but trees as dark masses
- *Road in Maine* (1914) — empty rural road, hard-edged
- *Cape Cod Afternoon* (1936) — geometric

Even his landscapes are architectural in feel — trees as dark simplified masses,
hills as planes, no atmospheric dissolution.

### Key references / further reading

- Gail Levin, *Edward Hopper: An Intimate Biography* (1995) — the definitive
  catalog
- Wieland Schmied, *Edward Hopper: Portraits of America* — strong on the
  realist-vs-impressionist boundary
- John Rewald, *The History of Impressionism* (1946) — canonical impressionism
  text
- Whitney Museum, *Edward Hopper's New York* (2022) — modern curatorial take
  on the urban work

## Implications for autoresearch

### What the judge is good for

- Reliable signal on architectural prompts (city, bars, nighttime, opera_house,
  cars, roads, bus_stop, schools, biking, park) where the LoRA produces
  3.8–4.4 range output
- 1.6+ point gap between weak-Hopper and strong-Hopper prompts gives the
  agent enough dynamic range to detect quality-preserving optimizations
- Substantive critiques the agent can read as failure-mode signal

### What needs fixing before full deployment

1. **Pin `temperature=0`** in `judge.py` — small remaining variance
2. **Drop or de-weight `prompt_fidelity`** — it's a per-prompt sanity check
   that the baseline already passes, not a relevant axis for the candidate-vs-
   baseline comparison the autoresearch is doing
3. **Add pairwise mode** — judge candidate vs baseline together, more reliable
   than absolute scoring
4. **Drop in 6–8 reference paintings** — including 2–3 Hopper landscapes
   (*Hills South Truro*, *Lighthouse at Two Lights*, *Cape Cod Evening*) so
   the judge calibrates correctly for landscape prompts too

## Two paths to start autoresearch

**Path 1 — restrict train set to architectural categories.** Drop nature,
landscape, vista. Use the 41 architectural prompts to pick ~10 train + ~30
holdout. Judge is reliable across this subset right now. Fastest start.

**Path 2 — load reference paintings, validate landscape calibration, use full
60.** Spend 10 min sourcing 6–8 paintings, re-run nature_001, see if score
jumps from 2.60 to 3.5+. If yes, full coverage. If no, fall back to Path 1.

**Recommendation:** Path 1 first — get the runner + orchestrator working with
a clean signal. Path 2 as a follow-up enhancement.
