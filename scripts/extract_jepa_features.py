"""
Extract per-timestep V-JEPA 2 + Wav2Vec2 features for all MELD and RAVDESS samples.

Saves one .pt file per sample to artifacts/jepa_features/.
Resumes from where it left off (skips existing files).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.jepa_features import (
    extract_and_save,
    load_audio_encoder,
    load_video_encoder,
)

OUTPUT_DIR = Path("artifacts/jepa_features")
MANIFEST_PATH = OUTPUT_DIR / "manifest.jsonl"


def load_curated(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name()}")
        mem = torch.cuda.get_device_properties(0).total_memory
        print(f"  VRAM: {mem / 1e9:.1f} GB")

    # Load datasets
    meld = load_curated("data/curated/meld.jsonl")
    ravdess = load_curated("data/curated/ravdess.jsonl")

    # Build sample list
    samples = []
    for row in meld:
        paths = row.get("modality_paths", {})
        video_path = paths.get("video")
        audio_path = paths.get("audio")
        label = row.get("canonical_label_core7")
        if not label:
            continue
        if video_path and Path(video_path).exists():
            samples.append({
                "sample_id": row["sample_id"],
                "video_path": video_path,
                "audio_path": audio_path if audio_path and Path(audio_path).exists() else video_path,
                "label": label,
                "dataset": "meld",
            })

    for row in ravdess:
        paths = row.get("modality_paths", {})
        audio_path = paths.get("audio")
        label = row.get("canonical_label_core7")
        if not label or not audio_path or not Path(audio_path).exists():
            continue
        samples.append({
            "sample_id": row["sample_id"],
            "video_path": None,
            "audio_path": audio_path,
            "label": label,
            "dataset": "ravdess",
        })

    print(f"\nTotal samples: {len(samples)}")
    print(f"  MELD (video+audio): {sum(1 for s in samples if s['dataset'] == 'meld')}")
    print(f"  RAVDESS (audio-only): {sum(1 for s in samples if s['dataset'] == 'ravdess')}")

    # Check existing
    existing = set()
    for pt_file in OUTPUT_DIR.glob("*.pt"):
        existing.add(pt_file.stem)

    pending = [
        s for s in samples
        if s["sample_id"].replace(":", "_").replace("/", "_") not in existing
    ]
    print(f"Already extracted: {len(existing)}")
    print(f"Pending: {len(pending)}")

    if not pending:
        print("All features already extracted!")
        return

    # Load encoders
    print("\nLoading V-JEPA 2 ViT-L encoder...")
    video_encoder = load_video_encoder(device)
    print("  V-JEPA 2 loaded")

    print("Loading Wav2Vec2-Base encoder...")
    audio_encoder = load_audio_encoder(device)
    print("  Wav2Vec2 loaded")

    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated() / 1e9
        print(f"\nGPU memory used by encoders: {allocated:.2f} GB")

    # Extract features
    print(f"\nExtracting features for {len(pending)} samples...")
    done = 0
    failed = 0
    start = time.time()

    manifest_handle = open(MANIFEST_PATH, "a", encoding="utf-8")

    for sample in pending:
        success = extract_and_save(
            sample_id=sample["sample_id"],
            video_path=sample["video_path"],
            audio_path=sample["audio_path"],
            label=sample["label"],
            video_encoder=video_encoder if sample["video_path"] else None,
            video_processor=None,
            audio_encoder=audio_encoder,
            device=device,
            output_dir=OUTPUT_DIR,
        )

        if success:
            done += 1
            safe_name = sample["sample_id"].replace(":", "_").replace("/", "_")
            entry = {
                "sample_id": sample["sample_id"],
                "dataset": sample["dataset"],
                "label": sample["label"],
                "feature_path": f"artifacts/jepa_features/{safe_name}.pt",
            }
            manifest_handle.write(json.dumps(entry) + "\n")
            manifest_handle.flush()
        else:
            failed += 1

        total = done + failed
        if total % 50 == 0 or total == len(pending):
            elapsed = time.time() - start
            rate = total / elapsed if elapsed > 0 else 0
            eta = (len(pending) - total) / rate if rate > 0 else 0
            print(
                f"  [{total}/{len(pending)}] "
                f"{done} ok, {failed} failed, "
                f"{rate:.1f}/s, ETA {eta / 60:.0f}m"
            )

    manifest_handle.close()
    elapsed = time.time() - start
    print(f"\nDone: {done} extracted, {failed} failed in {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
