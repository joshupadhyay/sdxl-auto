"""
Generate H100 baseline images for autoresearch eval prompts.

Reads data/prompts.json, prepends "hopper style painting, " to each prompt,
calls the deployed SDXLGenerator (sdxl-auto-h100-generate) once per prompt,
writes every PNG locally to outputs/h100_baselines_tmp/, copies the first
SAMPLE_COUNT to outputs/h100_samples/ for quick inspection, and bulk-uploads
all PNGs to the hopper-training-data volume under h100/.

Usage:
    python3 scripts/seed_h100_baselines.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_PATH = REPO_ROOT / "data" / "prompts.json"
LOCAL_TMP_DIR = REPO_ROOT / "outputs" / "h100_baselines_tmp"
LOCAL_SAMPLES_DIR = REPO_ROOT / "outputs" / "h100_samples"
SAMPLE_COUNT = 3

PROMPT_PREFIX = "hopper style painting, "

VOLUME_NAME = "hopper-training-data"
REMOTE_DIR = "h100"
APP_NAME = "sdxl-auto-h100-generate"
CLASS_NAME = "SDXLGenerator"


def main() -> None:
    prompts = json.loads(PROMPTS_PATH.read_text())
    print(f"Loaded {len(prompts)} prompts from {PROMPTS_PATH}")

    LOCAL_TMP_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    SDXLGenerator = modal.Cls.from_name(APP_NAME, CLASS_NAME)
    instance = SDXLGenerator()

    started_at = time.perf_counter()
    local_files: list[tuple[Path, str]] = []
    failures: list[tuple[str, str]] = []

    for i, entry in enumerate(prompts, 1):
        prompt_id = entry["id"]
        full_prompt = PROMPT_PREFIX + entry["prompt"]
        seed = entry["seed"]

        try:
            call_start = time.perf_counter()
            result = instance.generate.remote(
                prompt=full_prompt,
                run_name="v1",
                seed=seed,
            )
            call_elapsed = time.perf_counter() - call_start

            local_path = LOCAL_TMP_DIR / f"{prompt_id}.png"
            local_path.write_bytes(result[0])
            remote_path = f"{REMOTE_DIR}/{prompt_id}.png"
            local_files.append((local_path, remote_path))

            if i <= SAMPLE_COUNT:
                sample_path = LOCAL_SAMPLES_DIR / f"{prompt_id}.png"
                sample_path.write_bytes(result[0])

            elapsed = time.perf_counter() - started_at
            print(
                f"[{i:2d}/{len(prompts)}] {prompt_id:18s} "
                f"({entry['category']:12s}) "
                f"call={call_elapsed:5.2f}s  elapsed={elapsed:5.0f}s"
            )
        except Exception as exc:
            failures.append((prompt_id, str(exc)))
            print(f"[{i:2d}/{len(prompts)}] {prompt_id} FAILED: {exc}")

    if failures:
        print(f"\n{len(failures)} failure(s):")
        for prompt_id, err in failures:
            print(f"  - {prompt_id}: {err}")

    if not local_files:
        print("No files generated. Aborting upload.")
        return

    print(
        f"\nGeneration complete. Uploading {len(local_files)} files "
        f"to volume {VOLUME_NAME!r} under {REMOTE_DIR}/ ..."
    )
    volume = modal.Volume.from_name(VOLUME_NAME)
    with volume.batch_upload(force=True) as batch:
        for local_path, remote_path in local_files:
            batch.put_file(str(local_path), remote_path)

    print("Upload complete.")
    print(f"  Volume: {VOLUME_NAME}")
    print(f"  Path: {REMOTE_DIR}/")
    print(f"  Files: {len(local_files)}")
    print(f"  Local samples: {LOCAL_SAMPLES_DIR}")
    print(f"  Local cache: {LOCAL_TMP_DIR} (kept for retry / inspection)")

    total_seconds = time.perf_counter() - started_at
    print(f"\nTotal wall-clock time: {total_seconds:.0f}s")
    print(f"Mean per-prompt time:  {total_seconds / len(prompts):.2f}s")


if __name__ == "__main__":
    main()
