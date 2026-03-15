"""
JEPA emotion classification v2: class-weighted loss + per-dataset evaluation.

Improvements over v1:
  - Inverse-frequency class weighting to handle imbalanced MELD
  - Separate runs for RAVDESS-only, MELD-only, and combined
  - Only runs the best config (pretrained fine-tuned)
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

from backend.app.jepa_model import (
    COMMON_DIM,
    T_MAX,
    N_MODALITIES,
    JEPADataset,
    JEPAPredictor,
)

EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
SEED = 42


class JEPAClassifyModel(nn.Module):
    def __init__(self, predictor, video_proj, audio_proj, n_classes=7, freeze_backbone=False):
        super().__init__()
        self.predictor = predictor
        self.video_proj = video_proj
        self.audio_proj = audio_proj
        d = predictor.d_model

        if freeze_backbone:
            for param in predictor.parameters():
                param.requires_grad = False
            for param in video_proj.parameters():
                param.requires_grad = False
            for param in audio_proj.parameters():
                param.requires_grad = False

        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(0.2),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d // 2, n_classes),
        )

    def forward(self, video_raw, audio_raw, valid):
        B = video_raw.shape[0]
        M, T, D = N_MODALITIES, T_MAX, self.predictor.d_model
        device = video_raw.device

        video_proj = self.video_proj(video_raw)
        audio_proj = self.audio_proj(audio_raw)
        features = torch.stack([video_proj, audio_proj], dim=1)

        mod_ids = torch.arange(M, device=device).unsqueeze(1).expand(M, T)
        time_ids = torch.arange(T, device=device).unsqueeze(0).expand(M, T)
        pos_embed = self.predictor.modality_embed(mod_ids) + self.predictor.time_embed(time_ids)
        pos_embed = pos_embed.unsqueeze(0).expand(B, -1, -1, -1)

        tokens = self.predictor.input_proj(features) + pos_embed
        tokens = tokens.view(B, M * T, D)

        attn_valid = valid.view(B, M * T)
        padding_mask = ~attn_valid

        output = self.predictor.transformer(tokens, src_key_padding_mask=padding_mask)
        output = output.view(B, M, T, D)

        valid_expanded = valid.unsqueeze(-1).expand_as(output).float()
        pooled = (output * valid_expanded).sum(dim=(1, 2)) / valid_expanded.sum(dim=(1, 2)).clamp(min=1)

        return self.head(pooled)


def collate_fn(batch):
    return {
        "video_raw": torch.stack([b["video_raw"] for b in batch]),
        "audio_raw": torch.stack([b["audio_raw"] for b in batch]),
        "valid": torch.stack([b["valid"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch]),
    }


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in dataloader:
        video_raw = batch["video_raw"].to(device)
        audio_raw = batch["audio_raw"].to(device)
        valid = batch["valid"].to(device)
        labels = batch["label"].to(device)
        logits = model(video_raw, audio_raw, valid)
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
        video_raw = batch["video_raw"].to(device)
        audio_raw = batch["audio_raw"].to(device)
        valid = batch["valid"].to(device)
        logits = model(video_raw, audio_raw, valid)
        all_preds.append(logits.argmax(dim=1).cpu())
        all_labels.append(batch["label"])
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def compute_class_weights(labels: np.ndarray, n_classes: int = 7) -> torch.Tensor:
    """Inverse frequency weighting: rare classes get higher weight."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    # Inverse frequency, normalized so weights sum to n_classes
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * n_classes
    return torch.tensor(weights, dtype=torch.float32)


def run_experiment(
    name: str,
    dataset: JEPADataset,
    indices: list[int],
    labels: np.ndarray,
    checkpoint,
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

    sub_labels = labels  # labels already correspond to the indices passed in
    label_dist = Counter(sub_labels.tolist())
    print(f"  Samples: {len(indices)}")
    print(f"  Labels: {dict(sorted(label_dist.items()))}")

    if use_class_weights:
        weights = compute_class_weights(sub_labels)
        print(f"  Class weights: {[f'{w:.2f}' for w in weights.tolist()]}")
    else:
        weights = None

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    fold_preds = np.empty_like(sub_labels)
    fold_val_accs = []
    start_time = time.time()

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(sub_labels)), sub_labels)):
        # Map back to original dataset indices
        train_orig = [indices[i] for i in train_idx]
        val_orig = [indices[i] for i in val_idx]

        train_loader = DataLoader(
            Subset(dataset, train_orig), batch_size=batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=2, pin_memory=True,
        )
        val_loader = DataLoader(
            Subset(dataset, val_orig), batch_size=batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=2, pin_memory=True,
        )

        # Build model from pretrained checkpoint
        predictor = JEPAPredictor(
            d_model=COMMON_DIM, n_heads=8, n_layers=4,
            dim_feedforward=COMMON_DIM * 2,
        )
        video_proj = nn.Linear(1024, COMMON_DIM)
        audio_proj = nn.Linear(768, COMMON_DIM)

        if checkpoint is not None:
            predictor.load_state_dict(checkpoint["predictor_state_dict"])
            video_proj.load_state_dict(checkpoint["video_proj_state_dict"])
            audio_proj.load_state_dict(checkpoint["audio_proj_state_dict"])
        else:
            nn.init.xavier_uniform_(video_proj.weight)
            nn.init.xavier_uniform_(audio_proj.weight)

        model = JEPAClassifyModel(
            predictor, video_proj, audio_proj, n_classes=7, freeze_backbone=False,
        ).to(device)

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
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )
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
    overall_acc = (fold_preds == sub_labels).mean()
    label_names = np.array(EMOTIONS)
    report = classification_report(
        label_names[sub_labels], label_names[fold_preds],
        labels=EMOTIONS, output_dict=True, zero_division=0,
    )
    macro_f1 = report["macro avg"]["f1-score"]

    print(f"\n  OVERALL: accuracy={overall_acc:.4f}  macro_f1={macro_f1:.4f}  ({elapsed:.1f}s)")

    # Confusion matrix
    cm = confusion_matrix(sub_labels, fold_preds, labels=list(range(7)))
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
    parser.add_argument("--feature-dir", default="artifacts/jepa_features")
    parser.add_argument("--pretrained", default="artifacts/jepa_pretrain/best_model.pt")
    parser.add_argument("--output-dir", default="artifacts/jepa_classify_v2")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name()}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load pretrained
    pretrained_path = Path(args.pretrained)
    checkpoint = None
    if pretrained_path.exists():
        print(f"\nLoading pretrained: {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location="cpu", weights_only=False)
        print(f"  Epoch {checkpoint.get('epoch')}, val_loss={checkpoint.get('val_loss', '?')}")

    # Load dataset
    dataset = JEPADataset(feature_dir=args.feature_dir, masking=None)
    print(f"\nTotal dataset: {len(dataset)} samples")

    # Load manifest to know which samples are MELD vs RAVDESS
    manifest = []
    manifest_path = Path(args.feature_dir) / "manifest.jsonl"
    with open(manifest_path) as f:
        for line in f:
            manifest.append(json.loads(line))

    # Build index mapping: .pt filename -> dataset index
    # Dataset files are sorted, manifest entries have feature_path
    file_to_idx = {}
    for idx, f in enumerate(dataset.files):
        file_to_idx[f.name] = idx

    # Map each dataset file to its manifest entry (for dataset tag)
    fname_to_entry = {}
    for entry in manifest:
        fname = Path(entry["feature_path"]).name
        fname_to_entry[fname] = entry

    ravdess_indices = []
    meld_indices = []
    ravdess_labels = []
    meld_labels = []
    all_indices = []
    all_labels = []

    for idx, f in enumerate(dataset.files):
        entry = fname_to_entry.get(f.name)
        if entry is None:
            continue
        label_idx = dataset.LABEL_TO_IDX[entry["label"]]
        all_indices.append(idx)
        all_labels.append(label_idx)
        if entry["dataset"] == "ravdess":
            ravdess_indices.append(idx)
            ravdess_labels.append(label_idx)
        else:
            meld_indices.append(idx)
            meld_labels.append(label_idx)

    all_labels = np.array(all_labels)
    ravdess_labels = np.array(ravdess_labels)
    meld_labels = np.array(meld_labels)

    print(f"  RAVDESS: {len(ravdess_indices)} samples")
    print(f"  MELD: {len(meld_indices)} samples")

    all_results = {}

    # 1. RAVDESS only (audio, balanced)
    all_results["ravdess_weighted"] = run_experiment(
        "RAVDESS (audio-only, class-weighted)",
        dataset, ravdess_indices, ravdess_labels, checkpoint, device,
        epochs=args.epochs, batch_size=args.batch_size, n_folds=args.folds,
        use_class_weights=True,
    )

    # 2. MELD only (video+audio, imbalanced)
    all_results["meld_weighted"] = run_experiment(
        "MELD (video+audio, class-weighted)",
        dataset, meld_indices, meld_labels, checkpoint, device,
        epochs=args.epochs, batch_size=args.batch_size, n_folds=args.folds,
        use_class_weights=True,
    )

    # 3. Combined with class weights
    all_results["combined_weighted"] = run_experiment(
        "Combined (class-weighted)",
        dataset, all_indices, all_labels, checkpoint, device,
        epochs=args.epochs, batch_size=args.batch_size, n_folds=args.folds,
        use_class_weights=True,
    )

    # 4. Combined without weights (for comparison)
    all_results["combined_unweighted"] = run_experiment(
        "Combined (no class weights — baseline)",
        dataset, all_indices, all_labels, checkpoint, device,
        epochs=args.epochs, batch_size=args.batch_size, n_folds=args.folds,
        use_class_weights=False,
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
