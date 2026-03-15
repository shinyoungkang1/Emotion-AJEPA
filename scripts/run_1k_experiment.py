"""
1K Experiment: balanced sample selection, embedding, and evaluation.

Selects ~70 samples per emotion x 7 emotions x 2 datasets (RAVDESS audio + MELD video).
Embeds via Vertex AI, then runs all evaluation methods.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.vertex_smoke import (
    OrderedWriter,
    cosine_similarity,
    existing_item_keys,
    get_genai_client,
    load_embedding_rows,
    request_embedding,
    resolve_auth_context,
    resolve_embed_model,
    run_model_canary,
    OUTPUT_DIMENSION,
    SmokeItem,
)

EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
SAMPLES_PER_EMOTION = 70
SEED = 42
WORKERS = 2
OUTPUT_DIR = Path("artifacts/experiments/1k")
EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.jsonl"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"
EVAL_PATH = OUTPUT_DIR / "evaluation.json"
REPORT_PATH = OUTPUT_DIR / "report.md"


# ── Step 1: Select balanced samples ─────────────────────────────────

def load_manifest(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def select_balanced(manifest: list[dict], modality: str, n_per_emotion: int, rng: random.Random) -> list[dict]:
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in manifest:
        label = row.get("canonical_label_core7")
        if not label or label not in EMOTIONS:
            continue
        paths = row.get("modality_paths", {})
        if modality not in paths:
            continue
        # verify file exists
        if not Path(paths[modality]).exists():
            continue
        by_label[label].append(row)

    selected = []
    for emotion in EMOTIONS:
        candidates = by_label[emotion]
        rng.shuffle(candidates)
        selected.extend(candidates[:n_per_emotion])
    return selected


def build_smoke_item(row: dict, modality: str) -> SmokeItem:
    paths = row["modality_paths"]
    source_path = paths.get(modality)
    return SmokeItem(
        sample_id=row["sample_id"],
        dataset_id=row["dataset_id"],
        label=row["canonical_label_core7"],
        modality=modality,
        source_path=source_path,
        text=None,
    )


# ── Step 2: Embed ───────────────────────────────────────────────────

def run_embeddings(items: list[SmokeItem], auth_context, model: str) -> None:
    completed = existing_item_keys(EMBEDDINGS_PATH)
    pending = [item for item in items if (item.sample_id, item.modality) not in completed]

    print(f"Total items: {len(items)}, already done: {len(completed)}, pending: {len(pending)}")
    if not pending:
        print("All embeddings already exist, skipping.")
        return

    writer = OrderedWriter(EMBEDDINGS_PATH)
    done = 0
    failed = 0
    start = time.time()

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(request_embedding, item, auth_context, model): item
            for item in pending
        }
        for future in as_completed(futures):
            item = futures[future]
            try:
                row = future.result()
                writer.append(row)
                done += 1
                if done % 25 == 0 or done == len(pending):
                    elapsed = time.time() - start
                    rate = done / elapsed if elapsed > 0 else 0
                    eta = (len(pending) - done) / rate if rate > 0 else 0
                    print(f"  [{done}/{len(pending)}] {rate:.1f} samples/s, ETA {eta:.0f}s")
            except Exception as exc:
                failed += 1
                print(f"  FAILED {item.sample_id} {item.modality}: {exc}")

    print(f"Done: {done} embedded, {failed} failed")


# ── Step 3: Evaluate ────────────────────────────────────────────────

def centroid(embeddings: list[list[float]]) -> list[float]:
    n = len(embeddings)
    dim = len(embeddings[0])
    c = [0.0] * dim
    for emb in embeddings:
        for i in range(dim):
            c[i] += emb[i]
    for i in range(dim):
        c[i] /= n
    return c


def classify_nearest(emb, anchor_map):
    best_e, best_s = None, -999.0
    for e, a in anchor_map.items():
        s = cosine_similarity(emb, a)
        if s > best_s:
            best_s = s
            best_e = e
    return best_e, best_s


def eval_zero_shot(media_rows, client, model):
    """Zero-shot: embed emotion words, classify by nearest."""
    prompts = {
        "bare_word": {e: e for e in EMOTIONS},
        "rich_prompt": {e: f"a person expressing {e}" for e in EMOTIONS},
    }
    results = {}
    for strat_name, prompt_map in prompts.items():
        anchor_map = {}
        for emotion, prompt in prompt_map.items():
            r = client.models.embed_content(model=model, contents=prompt)
            anchor_map[emotion] = r.embeddings[0].values

        preds = []
        for row in media_rows:
            pred, score = classify_nearest(row["embedding"], anchor_map)
            preds.append({"actual": row["label"], "predicted": pred, "modality": row["modality"]})

        results[strat_name] = compute_metrics(preds)
    return results


def eval_kshot(media_rows, k: int):
    """k-shot: use k samples per emotion as anchors (centroid), test on rest. Stratified split."""
    by_mod = defaultdict(list)
    for r in media_rows:
        by_mod[r["modality"]].append(r)

    results = {}
    for mod, rows in by_mod.items():
        labels = [r["label"] for r in rows]
        label_counts = Counter(labels)
        min_count = min(label_counts[e] for e in EMOTIONS)

        if k >= min_count:
            results[mod] = {"skipped": True, "reason": f"k={k} >= min_count={min_count}"}
            continue

        # Stratified split: k per class for anchors, rest for test
        rng = random.Random(SEED)
        by_label = defaultdict(list)
        for r in rows:
            by_label[r["label"]].append(r)

        anchors_list = []
        test_list = []
        for emotion in EMOTIONS:
            items = by_label[emotion][:]
            rng.shuffle(items)
            anchors_list.extend(items[:k])
            test_list.extend(items[k:])

        anchor_map = {}
        for emotion in EMOTIONS:
            embs = [r["embedding"] for r in anchors_list if r["label"] == emotion]
            anchor_map[emotion] = centroid(embs)

        preds = []
        for r in test_list:
            pred, _ = classify_nearest(r["embedding"], anchor_map)
            preds.append({"actual": r["label"], "predicted": pred, "modality": mod})

        results[mod] = compute_metrics(preds)
        results[mod]["anchor_count"] = k * len(EMOTIONS)
        results[mod]["test_count"] = len(test_list)

    return results


def eval_linear_probe(media_rows):
    """Linear probe with 5-fold stratified CV."""
    by_mod = defaultdict(list)
    for r in media_rows:
        by_mod[r["modality"]].append(r)
    by_mod["audio+video"] = media_rows

    results = {}
    for mod, rows in by_mod.items():
        X = np.array([r["embedding"] for r in rows])
        y = np.array([r["label"] for r in rows])

        label_counts = Counter(y)
        min_count = min(label_counts.values())
        n_folds = min(5, min_count)
        if n_folds < 2:
            results[mod] = {"skipped": True, "reason": f"min_count={min_count} too small for CV"}
            continue

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
        y_pred = np.empty_like(y)

        for train_idx, test_idx in skf.split(X, y):
            clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
            clf.fit(X[train_idx], y[train_idx])
            y_pred[test_idx] = clf.predict(X[test_idx])

        preds = [{"actual": y[i], "predicted": y_pred[i], "modality": mod} for i in range(len(y))]
        results[mod] = compute_metrics(preds)
        results[mod]["cv_folds"] = n_folds

    return results


def compute_metrics(preds):
    by_mod = defaultdict(list)
    for p in preds:
        by_mod[p["modality"]].append(p)

    overall_correct = sum(1 for p in preds if p["actual"] == p["predicted"])
    overall_total = len(preds)

    confusion = defaultdict(lambda: defaultdict(int))
    for p in preds:
        confusion[p["actual"]][p["predicted"]] += 1

    per_class = {}
    for emotion in EMOTIONS:
        tp = confusion[emotion][emotion]
        fp = sum(confusion[other][emotion] for other in EMOTIONS if other != emotion)
        fn = sum(confusion[emotion][other] for other in EMOTIONS if other != emotion)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class[emotion] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }

    macro_f1 = sum(pc["f1"] for pc in per_class.values()) / len(per_class)

    modality_acc = {}
    for mod, mod_preds in by_mod.items():
        mc = sum(1 for p in mod_preds if p["actual"] == p["predicted"])
        modality_acc[mod] = {"correct": mc, "total": len(mod_preds), "accuracy": round(mc / len(mod_preds), 4)}

    return {
        "accuracy": round(overall_correct / overall_total, 4) if overall_total else 0,
        "correct": overall_correct,
        "total": overall_total,
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion": {a: dict(row) for a, row in confusion.items()},
        "by_modality": modality_acc,
    }


# ── Step 4: Report ──────────────────────────────────────────────────

def build_report(evaluation: dict) -> str:
    lines = ["# 1K Experiment Report", "", f"- model: `{evaluation['model']}`", f"- total samples: `{evaluation['total_samples']}`", ""]

    for section_name, section_key in [
        ("Zero-Shot (bare word)", ("zero_shot", "bare_word")),
        ("Zero-Shot (rich prompt)", ("zero_shot", "rich_prompt")),
        ("1-Shot", ("1_shot",)),
        ("5-Shot", ("5_shot",)),
        ("10-Shot", ("10_shot",)),
        ("Linear Probe (5-fold CV)", ("linear_probe",)),
    ]:
        lines.append(f"## {section_name}")
        lines.append("")

        if len(section_key) == 2:
            data = evaluation.get(section_key[0], {}).get(section_key[1], {})
        else:
            data = evaluation.get(section_key[0], {})

        if not data:
            lines.append("_No data_")
            lines.append("")
            continue

        # For k-shot and linear probe, iterate modalities
        if "accuracy" in data:
            lines.append(f"- accuracy: `{data['accuracy']}`  macro-F1: `{data.get('macro_f1', 'n/a')}`")
            if "by_modality" in data:
                for mod, stats in sorted(data["by_modality"].items()):
                    lines.append(f"  - {mod}: `{stats['correct']}/{stats['total']}` = `{stats['accuracy']}`")
            lines.append("")
        else:
            for mod, mod_data in sorted(data.items()):
                if isinstance(mod_data, dict) and "accuracy" in mod_data:
                    lines.append(f"- **{mod}**: accuracy=`{mod_data['accuracy']}`  macro-F1=`{mod_data.get('macro_f1', 'n/a')}`")
                elif isinstance(mod_data, dict) and "skipped" in mod_data:
                    lines.append(f"- **{mod}**: _{mod_data['reason']}_")
            lines.append("")

    # Summary table
    lines.extend(["## Summary", "", "| Method | Audio | Video | Combined | Macro-F1 |", "|---|---|---|---|---|"])

    def get_acc(section, sub=None):
        if sub:
            d = evaluation.get(section, {}).get(sub, {})
        else:
            d = evaluation.get(section, {})
        if "by_modality" in d:
            audio = d["by_modality"].get("audio", {}).get("accuracy", "-")
            video = d["by_modality"].get("video", {}).get("accuracy", "-")
            return str(audio), str(video), str(d.get("accuracy", "-")), str(d.get("macro_f1", "-"))
        elif "audio" in d:
            aa = d.get("audio", {}).get("accuracy", "-")
            va = d.get("video", {}).get("accuracy", "-")
            return str(aa), str(va), "-", "-"
        return "-", "-", str(d.get("accuracy", "-")), str(d.get("macro_f1", "-"))

    for label, section, sub in [
        ("Zero-shot (bare)", "zero_shot", "bare_word"),
        ("Zero-shot (rich)", "zero_shot", "rich_prompt"),
        ("1-shot", "1_shot", None),
        ("5-shot", "5_shot", None),
        ("10-shot", "10_shot", None),
        ("Linear probe", "linear_probe", None),
    ]:
        a, v, c, f1 = get_acc(section, sub)
        lines.append(f"| {label} | {a} | {v} | {c} | {f1} |")

    # Add linear probe per-modality
    lp = evaluation.get("linear_probe", {})
    for mod in ["audio", "video", "audio+video"]:
        md = lp.get(mod, {})
        if "accuracy" in md:
            lines.append(f"| Linear probe ({mod}) | - | - | {md['accuracy']} | {md.get('macro_f1', '-')} |")

    lines.append("")
    return "\n".join(lines)


# ── Main ─────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    # Step 1: Select samples
    print("=" * 70)
    print("STEP 1: Selecting balanced 1K sample set")
    print("=" * 70)

    ravdess = load_manifest("data/curated/ravdess.jsonl")
    meld = load_manifest("data/curated/meld.jsonl")

    ravdess_selected = select_balanced(ravdess, "audio", SAMPLES_PER_EMOTION, rng)
    meld_selected = select_balanced(meld, "video", SAMPLES_PER_EMOTION, rng)

    print(f"RAVDESS audio: {len(ravdess_selected)} samples")
    print(f"MELD video:    {len(meld_selected)} samples")

    ravdess_items = [build_smoke_item(r, "audio") for r in ravdess_selected]
    meld_items = [build_smoke_item(r, "video") for r in meld_selected]
    all_items = ravdess_items + meld_items

    print(f"Total: {len(all_items)} items")

    # Label distribution check
    for dataset_name, items in [("RAVDESS", ravdess_items), ("MELD", meld_items)]:
        dist = Counter(i.label for i in items)
        print(f"  {dataset_name}: {dict(sorted(dist.items()))}")

    # Save manifest
    manifest = {
        "total": len(all_items),
        "samples_per_emotion": SAMPLES_PER_EMOTION,
        "seed": SEED,
        "items": [
            {"sample_id": i.sample_id, "dataset_id": i.dataset_id, "label": i.label,
             "modality": i.modality, "source_path": i.source_path}
            for i in all_items
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved manifest: {MANIFEST_PATH}")

    # Step 2: Embed
    print()
    print("=" * 70)
    print("STEP 2: Running embeddings via Vertex AI")
    print("=" * 70)

    auth = resolve_auth_context()
    model = resolve_embed_model()

    canary = run_model_canary(auth, model)
    print(f"Canary OK: {canary['dimension']}d in {canary['request_seconds']}s")

    run_embeddings(all_items, auth, model)

    # Step 3: Load and evaluate
    print()
    print("=" * 70)
    print("STEP 3: Evaluation")
    print("=" * 70)

    rows = load_embedding_rows(EMBEDDINGS_PATH)
    item_keys = {(i.sample_id, i.modality) for i in all_items}
    media_rows = []
    seen = set()
    for r in rows:
        key = (r["sample_id"], r["modality"])
        if key in item_keys and key not in seen:
            seen.add(key)
            media_rows.append(r)

    print(f"Loaded {len(media_rows)} embeddings")
    mod_counts = Counter(r["modality"] for r in media_rows)
    print(f"  {dict(mod_counts)}")

    client = get_genai_client(auth)

    # Zero-shot
    print("\nRunning zero-shot...")
    zero_shot = eval_zero_shot(media_rows, client, model)
    for strat, metrics in zero_shot.items():
        print(f"  {strat}: accuracy={metrics['accuracy']} macro_f1={metrics['macro_f1']}")

    # k-shot
    for k in [1, 5, 10]:
        print(f"\nRunning {k}-shot...")
        kshot = eval_kshot(media_rows, k)
        for mod, metrics in kshot.items():
            if "accuracy" in metrics:
                print(f"  {mod}: accuracy={metrics['accuracy']} macro_f1={metrics['macro_f1']}")
            else:
                print(f"  {mod}: {metrics}")
        if k == 1:
            one_shot = kshot
        elif k == 5:
            five_shot = kshot
        elif k == 10:
            ten_shot = kshot

    # Linear probe
    print("\nRunning linear probe...")
    linear = eval_linear_probe(media_rows)
    for mod, metrics in linear.items():
        if "accuracy" in metrics:
            print(f"  {mod}: accuracy={metrics['accuracy']} macro_f1={metrics['macro_f1']} ({metrics.get('cv_folds', '?')}-fold CV)")

    # Save evaluation
    evaluation = {
        "model": model,
        "total_samples": len(media_rows),
        "samples_per_emotion": SAMPLES_PER_EMOTION,
        "zero_shot": zero_shot,
        "1_shot": one_shot,
        "5_shot": five_shot,
        "10_shot": ten_shot,
        "linear_probe": linear,
    }
    EVAL_PATH.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    print(f"\nSaved: {EVAL_PATH}")

    # Report
    report = build_report(evaluation)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Saved: {REPORT_PATH}")


if __name__ == "__main__":
    main()
