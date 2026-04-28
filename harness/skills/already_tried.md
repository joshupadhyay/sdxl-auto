# Configurations already explored manually

Registry of optimization configs that Josh manually tested before the autoresearch
agent took over. **Informational, not prescriptive.** The agent is encouraged
to revisit any of these in new combinations or under different conditions
(different precision, different scheduler, on H100 vs A10G, etc.). The point
is "build on what's known," not "avoid this list."

## Confirmed working — already in the H100 baseline

- `torch.backends.cuda.matmul.allow_tf32 = True`
- `torch.backends.cudnn.benchmark = True`
- `channels_last` memory format on UNet and VAE
- `pipeline.fuse_qkv_projections(vae=False)` on UNet
- LoRA baked into the snapshot (loaded once at @modal.enter, never reloaded)
- 4-step warmup inference at 1024² before snapshot capture
- fp16 precision throughout
- `madebyollin/sdxl-vae-fp16-fix` VAE

H100 baseline measured: ~3.75s warm latency at 50 steps, 1024², seed=42.

## Tried previously on A10G, didn't ship

- **Step reduction 50 → 35.** Preserved quality, ~33% latency improvement on A10G.
  Currently the deployed app uses 50 steps as default. Worth re-trying as a knob
  on H100. May be pushable lower (28? 25?) with a scheduler swap.

- **Regional `torch.compile`** (`compile_repeated_blocks(fullgraph=True)`). Made
  warm inferences ~17.7s on A10G but cold restores became ≥33s due to recompile
  after LoRA weight mutation post-snapshot.

  **Possible new angle on H100:** newer torch (we have 2.11), newer diffusers
  (0.37). Try compile *after* `fuse_lora_weights()` (so weights are immutable
  before compile). Or `mode='reduce-overhead'` which has a smaller cache
  invalidation surface than the regional approach.

## Open territory — things never tried

(Approximate priority order, but the agent should choose based on its own
reasoning + budget.)

- Scheduler swap (DPM++, Euler, UniPC at lower step counts — e.g., DPM++ @ 25 steps)
- VAE swap to TAESDXL (`madebyollin/taesdxl`) for tiny-VAE decode
- bf16 precision throughout
- fp8 attention (Hopper-only, requires careful application)
- FlashAttention 3 (Hopper-only)
- TensorRT compilation (requires ONNX export pipeline)
- stable-fast library integration (`pip install stable-fast`)
- CUDA graph capture (post-warmup, manual or via `torch.compile(mode="reduce-overhead")`)
- LoRA fold-into-base (`pipeline.fuse_lora_weights()`) before any compile
- Pre-compute prompt embeddings (same prompt, many seeds)
- Quantization (bitsandbytes int8 W-only)
