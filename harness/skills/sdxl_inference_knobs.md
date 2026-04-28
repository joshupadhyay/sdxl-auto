# SDXL inference optimization knobs

Reference of optimization knobs known to affect SDXL inference latency, with
notes on cost-of-experimentation and known failure modes. Use as informational
input — combinations and novel configurations are encouraged.

## Schedulers

Default: `DDPMScheduler`. Diffusers ships many SDXL-compatible alternatives:

- `DPMSolverMultistepScheduler` — often as good as DDPM at 25–30 steps that took
  DDPM 50. Try with `use_karras_sigmas=True` and `algorithm_type="dpmsolver++"`.
- `EulerDiscreteScheduler` — simple, often slightly faster than DPM++.
- `EulerAncestralDiscreteScheduler` — adds noise per step; can change look.
- `LCMScheduler` — designed for distilled (LCM) models. May not work without an
  LCM-LoRA layered on top.
- `UniPCMultistepScheduler` — modern, often competitive with DPM++.

Swap via `pipeline.scheduler = SchedulerClass.from_config(pipeline.scheduler.config)`.

## Attention backend

Default: torch SDPA (built into PyTorch 2.x). Alternatives:

- **xformers** — older but battle-tested. `pip install xformers`. Activate with
  `pipeline.enable_xformers_memory_efficient_attention()`.
- **FlashAttention 2** — `pip install flash-attn --no-build-isolation`. Generally
  the fastest non-Hopper-specific option.
- **FlashAttention 3** — Hopper-only (sm_90). Latest, fastest where supported.
  Requires CUDA ≥ 12.1, torch ≥ 2.4.

## Precision

- **fp16** (default) — works on all GPUs; fast.
- **bf16** — better numerical range than fp16, similar speed; sometimes more stable
  with attention math. Use `torch_dtype=torch.bfloat16` and `variant="fp16"` (note:
  diffusers reuses fp16 weights for bf16; quality usually identical).
- **fp8** — Hopper-only. Significant speedup (~1.5–2x) but quality risk; safest to
  apply only to attention matmuls, not VAE.

## torch.compile

- `compile_mode="reduce-overhead"` — fast compile (~30s), modest speedup, smallest
  cache invalidation surface.
- `compile_mode="max-autotune"` — slow compile (~90s+), biggest speedup, OOM risk
  on H100 if other memory in use.
- `fullgraph=True` — captures whole graph; fails on dynamic control flow (e.g.,
  schedulers with conditional branches).
- Compile targets:
  - `unet.compile()` — most common, biggest win
  - `unet.compile_repeated_blocks(fullgraph=True)` — regional, smaller cache, but
    historically broke on LoRA weight mutation
  - `pipeline.vae.decode = torch.compile(...)` — VAE decode is a chunky tail; worth
    compiling separately
  - Full pipeline compile — all-or-nothing

## VAE alternatives

- `madebyollin/sdxl-vae-fp16-fix` (default) — addresses fp16 NaNs in stock SDXL VAE.
- `madebyollin/taesdxl` — tiny VAE (~1M params vs ~83M), much faster decode (~1s
  saved), slight quality drop. Very promising for latency-critical paths.
- Stock SDXL VAE — slow, NaN-prone in fp16.

## Memory format

- `channels_last` — currently enabled on UNet+VAE. Generally good for conv-heavy
  nets on Tensor Cores. Apply per-module: `module.to(memory_format=torch.channels_last)`.

## CUDA graph capture

After warmup, capture a CUDA graph for the unet forward pass to skip kernel launch
overhead per step. Tricky with dynamic input shapes (e.g., variable batch sizes,
classifier-free guidance toggle). Use `torch.cuda.CUDAGraph()` directly or `torch.compile(mode="reduce-overhead")` (which does graph capture under the hood).

## Caches and pre-computation

- `pipeline.fuse_qkv_projections()` — currently enabled. Fuses Q/K/V matmuls.
- `pipeline.fuse_lora_weights()` — merges LoRA delta into base UNet weights.
  Currently NOT called (LoRA is loaded but not fused). Fusing pre-compile may
  let `torch.compile` work without recompile-on-LoRA blowup.
- Pre-compute prompt embeddings — for benchmarking with the same prompt across
  many seeds, skip the text encoder per call.

## Heavy hitters (Tier C / code-level)

Things that require Python code in `pre_init_code` / `post_init_code`:

- **stable-fast** — opinionated SDXL acceleration library (graph compilation +
  CUDA graphs + custom kernels). Drop-in `compile_pipe(pipeline)`.
- **TensorRT** — NVIDIA's compiler. Requires ONNX export, then trtexec compile.
  Big speedup but rigid (fixed shapes).
- **oneflow** — alternate runtime claiming SDXL speedups. `import onediff`.
- **bitsandbytes int8 W-only** — quantize UNet weights to int8 with on-the-fly
  fp16 dequant. Risk: quality regression on subtle features.

## Things that probably don't help (or hurt)

- `pipeline.enable_attention_slicing()` — saves memory at cost of latency. Only
  useful if OOM is the bottleneck, which it isn't on H100.
- `pipeline.enable_model_cpu_offload()` — moves modules between GPU/CPU. Pure cost
  on H100 (we have 80GB; offloading is for tiny GPUs).
- Very low step counts (<15) without LCM-style distillation — quality collapses.
