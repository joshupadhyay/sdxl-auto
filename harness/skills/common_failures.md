# Common failure modes & debugging hints

When a candidate fails, the runner emits a `failure_tag`. This file maps tags
to diagnostic hints so the agent can reason about *why* the last attempt failed
and propose a fix.

## `recompile_blowup`

`torch.compile` recompiled mid-run (or during warmup), making cold-restore much
slower than expected. Common causes:

- LoRA weights mutated post-compile (e.g., `load_lora_weights()` called after
  the unet was compiled — weights change, cache invalidates)
- Input shape changes between calls (different image sizes, different batch sizes)
- A scheduler config flag changes (e.g., `use_karras_sigmas` toggled)

**Fix attempts:**
- Call `pipeline.fuse_lora_weights()` BEFORE `torch.compile(...)`
- Use `compile_mode="reduce-overhead"` (smaller cache footprint)
- Lock all input shapes (e.g., always 1024×1024)
- Compile only the unet, not the full pipeline

## `oom_during_compile`

Out of memory during `torch.compile` graph construction. `max-autotune` is
particularly memory-hungry — it explores many kernel variants and holds
intermediate tensors during search.

**Fix attempts:**
- Try `compile_mode="reduce-overhead"`
- Disable `fullgraph=True`
- Compile only the unet (not VAE, not text encoder)
- Reduce `max_autotune_search_space` (advanced)

## `nan_output`

Generated image is NaN or all black/all white. Common causes:

- bf16 + certain attention backends (numerical issues in attention softmax)
- fp8 applied to layers that aren't fp8-safe (e.g., final unet output projection)
- VAE in fp16 without the fp16-fix variant (stock VAE overflows)
- Compile + LoRA without proper fusing

**Fix attempts:**
- Confirm VAE is `madebyollin/sdxl-vae-fp16-fix`, not stock
- Try `pipeline.upcast_vae()` (or set VAE to fp32 at decode time)
- For bf16: use SDPA (avoid xformers/FlashAttention which have stricter dtype
  requirements)
- For fp8: apply only to attention QKV matmuls, not the final projections

## `slow_warmup`

`@modal.enter()` takes too long (>120s on H100). Usually caused by `max-autotune`
compile mode or VAE compilation.

**Fix attempts:**
- Smaller compile mode (`reduce-overhead`)
- Skip compile entirely for this candidate
- Pre-compute prompt embeddings outside the snapshot if applicable

## `recompile_blowup_lora`

Specific subclass of `recompile_blowup`: compile cache invalidates because the
LoRA delta is being applied as a graph mutation rather than a fused weight.

**Fix attempts:**
- `pipeline.fuse_lora_weights()` BEFORE compile (one-time fold)
- Then `pipeline.unload_lora_weights()` after fusing (clears the LoRA layer
  references that confuse the compile cache)
- Then compile

## `oom_runtime`

Out of memory during inference (not during compile). Less common on H100 (80GB)
than A10G (24GB), but possible if:

- Multiple compile graph variants are cached simultaneously
- VAE decode at high resolution (>1024²) holds a lot of activation memory

**Fix attempts:**
- Force VAE to decode in tiles (`pipeline.vae.enable_tiling()`)
- Reduce compile cache size
- Generate at 1024² and resize externally (already the default flow)

## `judge_fail_low_score`

Tier 2 judge returned FAIL with low rubric scores. The image generated but
doesn't read as Hopper.

**Likely causes:**
- Aggressive precision drop (fp8 everywhere)
- Wrong VAE (e.g., stock SDXL VAE produces washed-out colors)
- Quantization that hit color-sensitive layers
- Custom kernel that subtly changes the attention math

**Fix attempts:**
- Bisect: revert one change at a time to find which knob broke it
- Read the judge's `critique` field — it usually says what's off (palette, light,
  composition, etc.)

## `judge_disagreement`

Multiple judge calls on the same image return inconsistent verdicts. The image
is borderline.

**Fix attempts:**
- Pairwise vs baseline (more reliable than absolute)
- Majority vote across more judge calls
- Surface to human spot-check before accepting

## `deploy_failure`

`modal deploy` failed for the candidate's app. Could be:

- Image build failed (incompatible deps, e.g., flash-attn vs torch version)
- App name collision (the candidate_id was somehow reused)
- Modal-side rate limit / quota

**Fix attempts:**
- Read the deploy error message
- For dep conflicts: pin specific versions in the candidate's image config
- For app name: bump the candidate_id

## `timeout`

Single inference exceeded the per-call timeout (default 30s). Probably a
pathological compile or runtime hang.

**Fix attempts:**
- Increase timeout
- Bisect what's hanging (most likely: compile cache miss; second-most: VAE)
