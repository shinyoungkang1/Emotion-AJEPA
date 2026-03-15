"""
Full dataset embedding run: all RAVDESS audio + all MELD video via Vertex AI.
Resumes from any previously embedded samples.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.vertex_smoke import (
    OrderedWriter,
    SmokeItem,
    existing_item_keys,
    request_embedding,
    resolve_auth_context,
    resolve_embed_model,
    run_model_canary,
)

WORKERS = 2
OUTPUT_DIR = Path("artifacts/experiments/full")
EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.jsonl"


def load_manifest(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def build_item(row: dict, modality: str) -> SmokeItem | None:
    paths = row.get("modality_paths", {})
    source_path = paths.get(modality)
    if not source_path or not Path(source_path).exists():
        return None
    label = row.get("canonical_label_core7")
    if not label:
        return None
    return SmokeItem(
        sample_id=row["sample_id"],
        dataset_id=row["dataset_id"],
        label=label,
        modality=modality,
        source_path=source_path,
        text=None,
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load manifests
    ravdess = load_manifest("data/curated/ravdess.jsonl")
    meld = load_manifest("data/curated/meld.jsonl")

    # Build items: RAVDESS audio + MELD video
    all_items: list[SmokeItem] = []
    for row in ravdess:
        item = build_item(row, "audio")
        if item:
            all_items.append(item)
    for row in meld:
        item = build_item(row, "video")
        if item:
            all_items.append(item)

    label_dist = Counter(i.label for i in all_items)
    mod_dist = Counter(i.modality for i in all_items)
    print(f"Total items: {len(all_items)}")
    print(f"  By modality: {dict(mod_dist)}")
    print(f"  By label: {dict(sorted(label_dist.items()))}")

    # Check what's already done
    completed = existing_item_keys(EMBEDDINGS_PATH)
    pending = [i for i in all_items if (i.sample_id, i.modality) not in completed]
    print(f"Already embedded: {len(completed)}")
    print(f"Pending: {len(pending)}")

    if not pending:
        print("All done!")
        return

    # Auth + canary
    auth = resolve_auth_context()
    model = resolve_embed_model()
    canary = run_model_canary(auth, model)
    print(f"Canary OK: {canary['dimension']}d in {canary['request_seconds']}s")
    print(f"Model: {model}")
    print(f"Workers: {WORKERS}")
    est_seconds = len(pending) / (WORKERS * 0.25)
    print(f"Estimated time: ~{est_seconds/3600:.1f} hours")
    print()

    # Run
    writer = OrderedWriter(EMBEDDINGS_PATH)
    done = 0
    failed = 0
    start = time.time()

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(request_embedding, item, auth, model): item
            for item in pending
        }
        for future in as_completed(futures):
            item = futures[future]
            try:
                row = future.result()
                writer.append(row)
                done += 1
                if done % 50 == 0 or done == len(pending):
                    elapsed = time.time() - start
                    rate = done / elapsed if elapsed > 0 else 0
                    eta = (len(pending) - done) / rate if rate > 0 else 0
                    print(f"  [{done}/{len(pending)}] {rate:.1f}/s  ETA {eta/60:.0f}m  ({item.modality})")
            except Exception as exc:
                failed += 1
                if failed <= 10:
                    print(f"  FAILED {item.sample_id} {item.modality}: {exc}")
                elif failed == 11:
                    print("  (suppressing further failure messages)")

    elapsed = time.time() - start
    print(f"\nDone: {done} embedded, {failed} failed in {elapsed/60:.1f} minutes")


if __name__ == "__main__":
    main()
