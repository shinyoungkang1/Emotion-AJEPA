"""
Pre-extract mel spectrograms for A-JEPA classification.

Decodes all audio files once, saves normalized mel spectrograms as .pt files.
This avoids re-decoding audio every epoch during training.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.ajepa_model import (
    LABEL_TO_IDX,
    AJEPAPretrainDataset,
)


def main():
    data_dir = Path("data")
    output_dir = Path("artifacts/ajepa_mels")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect all audio paths with labels and dataset tags
    entries = []

    # RAVDESS
    ravdess_manifest = data_dir / "curated" / "ravdess.jsonl"
    if ravdess_manifest.exists():
        with open(ravdess_manifest) as f:
            for line in f:
                entry = json.loads(line)
                label = entry["canonical_label_core7"]
                if label not in LABEL_TO_IDX:
                    continue
                audio_path = entry["modality_paths"].get("audio")
                if audio_path:
                    entries.append({
                        "audio_path": str(data_dir.parent / audio_path),
                        "label": label,
                        "label_idx": LABEL_TO_IDX[label],
                        "dataset": "ravdess",
                        "sample_id": entry["sample_id"],
                    })

    # MELD
    meld_manifest = data_dir / "curated" / "meld.jsonl"
    if meld_manifest.exists():
        with open(meld_manifest) as f:
            for line in f:
                entry = json.loads(line)
                label = entry["canonical_label_core7"]
                if label not in LABEL_TO_IDX:
                    continue
                audio_path = entry["modality_paths"].get("audio")
                if audio_path:
                    entries.append({
                        "audio_path": str(data_dir.parent / audio_path),
                        "label": label,
                        "label_idx": LABEL_TO_IDX[label],
                        "dataset": "meld",
                        "sample_id": entry["sample_id"],
                    })

    print(f"Total entries: {len(entries)}")

    # Use the dataset class just for audio loading + mel extraction
    dummy_dataset = AJEPAPretrainDataset(
        [e["audio_path"] for e in entries], augment=False
    )

    # Extract and save
    manifest_lines = []
    success = 0
    failed = 0
    t0 = time.time()

    for i, entry in enumerate(entries):
        sample = dummy_dataset[i]
        mel = sample["mel"]  # (1, 128, 512)

        if mel.abs().sum() == 0:
            failed += 1
            continue

        safe_id = entry["sample_id"].replace(":", "_").replace("/", "_")
        out_path = output_dir / f"{safe_id}.pt"
        torch.save({
            "mel": mel,
            "label": entry["label"],
            "label_idx": entry["label_idx"],
            "dataset": entry["dataset"],
            "sample_id": entry["sample_id"],
        }, out_path)

        manifest_lines.append(json.dumps({
            "feature_path": str(out_path),
            "label": entry["label"],
            "label_idx": entry["label_idx"],
            "dataset": entry["dataset"],
            "sample_id": entry["sample_id"],
        }))
        success += 1

        if (i + 1) % 500 == 0 or i == len(entries) - 1:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(entries) - i - 1) / rate
            print(f"  [{i+1}/{len(entries)}] {success} ok, {failed} failed  ({rate:.0f}/s, ETA {eta:.0f}s)")

    # Save manifest
    manifest_path = output_dir / "manifest.jsonl"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s: {success} extracted, {failed} failed")
    print(f"Saved: {manifest_path}")


if __name__ == "__main__":
    main()
