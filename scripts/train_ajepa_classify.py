"""
A-JEPA downstream emotion classification.

Loads pre-extracted mel spectrograms (cached .pt files) and evaluates
pretrained A-JEPA encoder for emotion recognition.

Runs experiments:
  1. Pretrained frozen (linear probe)
  2. Pretrained fine-tuned (end-to-end)
  3. From scratch baseline (no pretraining)

Evaluates on RAVDESS, MELD, and combined datasets.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.ajepa_model import (
    EMOTIONS,
    AJEPAClassifier,
    CachedMelDataset,
    ViTEncoder,
)

SEED = 42


def collate_fn(batch):
    return {
        "mel": torch.stack([b["mel"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch]),
    }


def compute_class_weights(labels: np.ndarray, n_classes: int = 7) -> torch.Tensor:
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * n_classes
    return torch.tensor(weights, dtype=torch.float32)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in dataloader:
        mel = batch["mel"].to(device)
        labels = batch["label"].to(device)
        logits = model(mel)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1.0
        )
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += len(labels)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    for batch in dataloader:
        mel = batch["mel"].to(device)
        logits = model(mel)
        all_preds.append(logits.argmax(dim=1).cpu())
        all_labels.append(batch["label"])
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def run_experiment(
    name: str,
    dataset,
    labels: np.ndarray,
    build_model_fn,
    device: torch.device,
    epochs: int = 80,
    lr: float = 1e-4,
    batch_size: int = 64,
    n_folds: int = 5,
    use_class_weights: bool = True,
):
    print(f"\n{'='*70}")
    print(f"Experiment: {name}")
    print(f"{'='*70}")

    label_dist = Counter(labels.tolist())
    print(f"  Samples: {len(labels)}")
    print(f"  Labels: {dict(sorted(label_dist.items()))}")

    if use_class_weights:
        weights = compute_class_weights(labels)
        print(f"  Class weights: {[f'{w:.2f}' for w in weights.tolist()]}")
    else:
        weights = None

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    fold_preds = np.empty_like(labels)
    fold_val_accs = []
    start_time = time.time()

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        train_loader = DataLoader(
            Subset(dataset, train_idx), batch_size=batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=4, pin_memory=True,
        )
        val_loader = DataLoader(
            Subset(dataset, val_idx), batch_size=batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=4, pin_memory=True,
        )

        model = build_model_fn().to(device)

        if fold_idx == 0:
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  Trainable params: {n_trainable:,}")

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr, weight_decay=0.01,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        if weights is not None:
            criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        else:
            criterion = nn.CrossEntropyLoss()

        best_val_acc = 0.0
        best_state = None

        for epoch in range(epochs):
            train_one_epoch(model, train_loader, criterion, optimizer, device)
            scheduler.step()
            preds, gt = evaluate(model, val_loader, device)
            val_acc = (preds == gt).mean()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        preds, gt = evaluate(model, val_loader, device)
        fold_preds[val_idx] = preds
        fold_val_accs.append(best_val_acc)
        print(f"  Fold {fold_idx+1}/{n_folds}: val_acc={best_val_acc:.4f}")

    elapsed = time.time() - start_time
    overall_acc = (fold_preds == labels).mean()
    label_names = np.array(EMOTIONS)
    report = classification_report(
        label_names[labels], label_names[fold_preds],
        labels=EMOTIONS, output_dict=True, zero_division=0,
    )
    macro_f1 = report["macro avg"]["f1-score"]

    print(f"\n  OVERALL: accuracy={overall_acc:.4f}  macro_f1={macro_f1:.4f}  ({elapsed:.1f}s)")

    # Confusion matrix
    cm = confusion_matrix(labels, fold_preds, labels=list(range(7)))
    print(f"\n  {'':>12s} | " + " | ".join(f"{e:>8s}" for e in EMOTIONS))
    print(f"  " + "-" * 90)
    for i, actual in enumerate(EMOTIONS):
        row_total = cm[i].sum()
        if row_total == 0:
            continue
        cells = []
        for j in range(7):
            c = cm[i][j]
            mark = f"[{c}]" if i == j and c else (str(c) if c else ".")
            cells.append(f"{mark:>8s}")
        recall = cm[i][i] / row_total if row_total > 0 else 0
        print(f"  {actual:>12s} | " + " | ".join(cells) + f"  ({recall:.0%})")

    # Per-class F1
    print()
    for emotion in EMOTIONS:
        if emotion in report:
            stats = report[emotion]
            print(f"  {emotion:>12s}: P={stats['precision']:.3f} R={stats['recall']:.3f} F1={stats['f1-score']:.3f}")

    return {
        "accuracy": round(float(overall_acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "elapsed_seconds": round(elapsed, 1),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mel-dir", default="artifacts/ajepa_mels")
    parser.add_argument("--pretrained", default="artifacts/ajepa_pretrain/best_model.pt")
    parser.add_argument("--output-dir", default="artifacts/ajepa_classify")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name()}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load cached mel datasets
    ravdess_dataset = CachedMelDataset(args.mel_dir, dataset_filter="ravdess")
    meld_dataset = CachedMelDataset(args.mel_dir, dataset_filter="meld")
    combined_dataset = CachedMelDataset(args.mel_dir)

    ravdess_labels = np.array([e["label_idx"] for e in ravdess_dataset.entries])
    meld_labels = np.array([e["label_idx"] for e in meld_dataset.entries])
    combined_labels = np.array([e["label_idx"] for e in combined_dataset.entries])

    print(f"\nDataset sizes:")
    print(f"  RAVDESS: {len(ravdess_dataset)} samples")
    print(f"  MELD: {len(meld_dataset)} samples")
    print(f"  Combined: {len(combined_dataset)} samples")

    # Load pretrained checkpoint
    pretrained_path = Path(args.pretrained)
    checkpoint = None
    if pretrained_path.exists():
        print(f"\nLoading pretrained A-JEPA: {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location="cpu", weights_only=False)
        print(f"  Epoch {checkpoint.get('epoch')}, val_loss={checkpoint.get('val_loss', '?')}")

    all_results = {}

    # --- RAVDESS experiments ---
    if len(ravdess_dataset) > 0:
        if checkpoint is not None:
            def build_ravdess_frozen():
                encoder = ViTEncoder()
                encoder.load_state_dict(checkpoint["encoder_state_dict"])
                return AJEPAClassifier(encoder, n_classes=7, freeze_encoder=True)

            all_results["ravdess_frozen"] = run_experiment(
                "RAVDESS — A-JEPA frozen (linear probe)",
                ravdess_dataset, ravdess_labels, build_ravdess_frozen, device,
                epochs=args.epochs, lr=5e-4, batch_size=args.batch_size,
                n_folds=args.folds,
            )

            def build_ravdess_finetune():
                encoder = ViTEncoder()
                encoder.load_state_dict(checkpoint["encoder_state_dict"])
                return AJEPAClassifier(encoder, n_classes=7, freeze_encoder=False)

            all_results["ravdess_finetuned"] = run_experiment(
                "RAVDESS — A-JEPA fine-tuned",
                ravdess_dataset, ravdess_labels, build_ravdess_finetune, device,
                epochs=args.epochs, lr=1e-4, batch_size=args.batch_size,
                n_folds=args.folds,
            )

        def build_ravdess_scratch():
            encoder = ViTEncoder()
            return AJEPAClassifier(encoder, n_classes=7, freeze_encoder=False)

        all_results["ravdess_scratch"] = run_experiment(
            "RAVDESS — from scratch (no pretraining)",
            ravdess_dataset, ravdess_labels, build_ravdess_scratch, device,
            epochs=args.epochs, lr=3e-4, batch_size=args.batch_size,
            n_folds=args.folds,
        )

    # --- Combined experiments ---
    if checkpoint is not None:
        def build_combined_finetune():
            encoder = ViTEncoder()
            encoder.load_state_dict(checkpoint["encoder_state_dict"])
            return AJEPAClassifier(encoder, n_classes=7, freeze_encoder=False)

        all_results["combined_finetuned"] = run_experiment(
            "Combined — A-JEPA fine-tuned",
            combined_dataset, combined_labels, build_combined_finetune, device,
            epochs=args.epochs, lr=1e-4, batch_size=args.batch_size,
            n_folds=args.folds,
        )

    def build_combined_scratch():
        encoder = ViTEncoder()
        return AJEPAClassifier(encoder, n_classes=7, freeze_encoder=False)

    all_results["combined_scratch"] = run_experiment(
        "Combined — from scratch",
        combined_dataset, combined_labels, build_combined_scratch, device,
        epochs=args.epochs, lr=3e-4, batch_size=args.batch_size,
        n_folds=args.folds,
    )

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"\n{'Experiment':<40s} {'Accuracy':>10s} {'Macro-F1':>10s} {'Time':>8s}")
    print("-" * 72)
    for name, res in all_results.items():
        print(f"{name:<40s} {res['accuracy']:>10.4f} {res['macro_f1']:>10.4f} {res['elapsed_seconds']:>7.1f}s")

    results_path = output_dir / "results.json"
    results_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved: {results_path}")


if __name__ == "__main__":
    main()
