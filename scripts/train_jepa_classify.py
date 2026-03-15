"""
Downstream emotion classification using pretrained JEPA predictor.

Loads the pretrained predictor + projection layers, freezes them,
trains a classification head on top.
Also runs a from-scratch baseline for comparison.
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
    """
    End-to-end model for classification:
    raw features -> projection -> predictor transformer -> pool -> head.
    """

    def __init__(
        self,
        predictor: JEPAPredictor,
        video_proj: nn.Linear,
        audio_proj: nn.Linear,
        n_classes: int = 7,
        freeze_backbone: bool = True,
    ):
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

        # Project to common dim
        video_proj = self.video_proj(video_raw)  # (B, T, D)
        audio_proj = self.audio_proj(audio_raw)  # (B, T, D)
        features = torch.stack([video_proj, audio_proj], dim=1)  # (B, 2, T, D)

        # Run through predictor transformer (no masking)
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

        # Mean pool over valid positions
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
        labels = batch["label"]

        logits = model(video_raw, audio_raw, valid)
        preds = logits.argmax(dim=1).cpu()
        all_preds.append(preds)
        all_labels.append(labels)

    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def count_params(model, trainable_only=True):
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def run_config(
    name: str,
    dataset: JEPADataset,
    labels: np.ndarray,
    build_model_fn,
    device: torch.device,
    epochs: int = 80,
    lr: float = 5e-4,
    batch_size: int = 32,
    n_folds: int = 5,
):
    print(f"\n{'='*70}")
    print(f"Config: {name}")
    print(f"{'='*70}")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    fold_preds = np.empty_like(labels)
    fold_val_accs = []
    n_trainable = 0
    n_total = 0
    start_time = time.time()

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)

        train_loader = DataLoader(
            train_subset, batch_size=batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=2, pin_memory=True,
        )
        val_loader = DataLoader(
            val_subset, batch_size=batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=2, pin_memory=True,
        )

        model = build_model_fn().to(device)

        if fold_idx == 0:
            n_trainable = count_params(model, trainable_only=True)
            n_total = count_params(model, trainable_only=False)
            print(f"  Trainable params: {n_trainable:,} / Total: {n_total:,}")

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr, weight_decay=0.01,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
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
        cells = []
        for j in range(7):
            c = cm[i][j]
            mark = f"[{c}]" if i == j and c else (str(c) if c else ".")
            cells.append(f"{mark:>8s}")
        print(f"  {actual:>12s} | " + " | ".join(cells))

    return {
        "accuracy": round(float(overall_acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "mean_val_acc": round(float(np.mean(fold_val_accs)), 4),
        "elapsed_seconds": round(elapsed, 1),
        "trainable_params": n_trainable,
        "total_params": n_total,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-dir", default="artifacts/jepa_features")
    parser.add_argument("--pretrained", default="artifacts/jepa_pretrain/best_model.pt")
    parser.add_argument("--output-dir", default="artifacts/jepa_classify")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name()}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load pretrained checkpoint
    pretrained_path = Path(args.pretrained)
    has_pretrained = pretrained_path.exists()

    if has_pretrained:
        print(f"\nLoading pretrained model from {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location="cpu", weights_only=False)
        pretrained_epoch = checkpoint.get("epoch", "?")
        pretrained_val_loss = checkpoint.get("val_loss", "?")
        print(f"  Pretrained at epoch {pretrained_epoch}, val_loss={pretrained_val_loss}")

    # Dataset (no masking for classification)
    dataset = JEPADataset(feature_dir=args.feature_dir, masking=None)
    print(f"\nDataset: {len(dataset)} samples")

    # Extract labels for stratification
    labels = np.array([dataset[i]["label"] for i in range(len(dataset))])
    label_dist = Counter(labels.tolist())
    print(f"  Label distribution: {dict(sorted(label_dist.items()))}")

    all_results = {}

    # Helper to build projectors
    def make_projectors(from_checkpoint=False):
        video_proj = nn.Linear(1024, COMMON_DIM)
        audio_proj = nn.Linear(768, COMMON_DIM)
        if from_checkpoint and has_pretrained:
            video_proj.load_state_dict(checkpoint["video_proj_state_dict"])
            audio_proj.load_state_dict(checkpoint["audio_proj_state_dict"])
        else:
            nn.init.xavier_uniform_(video_proj.weight)
            nn.init.xavier_uniform_(audio_proj.weight)
        return video_proj, audio_proj

    def make_predictor(from_checkpoint=False):
        predictor = JEPAPredictor(
            d_model=COMMON_DIM, n_heads=8, n_layers=4,
            dim_feedforward=COMMON_DIM * 2,
        )
        if from_checkpoint and has_pretrained:
            predictor.load_state_dict(checkpoint["predictor_state_dict"])
        return predictor

    # Config A: Pretrained backbone frozen + classifier head
    if has_pretrained:
        def build_frozen():
            predictor = make_predictor(from_checkpoint=True)
            video_proj, audio_proj = make_projectors(from_checkpoint=True)
            return JEPAClassifyModel(
                predictor, video_proj, audio_proj,
                n_classes=7, freeze_backbone=True,
            )

        all_results["A_pretrained_frozen"] = run_config(
            "A: Pretrained JEPA (frozen) + classifier head",
            dataset, labels, build_frozen, device,
            epochs=args.epochs, lr=5e-4, batch_size=args.batch_size,
            n_folds=args.folds,
        )

    # Config B: Pretrained backbone fine-tuned
    if has_pretrained:
        def build_finetune():
            predictor = make_predictor(from_checkpoint=True)
            video_proj, audio_proj = make_projectors(from_checkpoint=True)
            return JEPAClassifyModel(
                predictor, video_proj, audio_proj,
                n_classes=7, freeze_backbone=False,
            )

        all_results["B_pretrained_finetuned"] = run_config(
            "B: Pretrained JEPA (fine-tuned) + classifier head",
            dataset, labels, build_finetune, device,
            epochs=args.epochs, lr=1e-4, batch_size=args.batch_size,
            n_folds=args.folds,
        )

    # Config C: From scratch (no pretraining), 4 layers
    def build_scratch():
        predictor = make_predictor(from_checkpoint=False)
        video_proj, audio_proj = make_projectors(from_checkpoint=False)
        return JEPAClassifyModel(
            predictor, video_proj, audio_proj,
            n_classes=7, freeze_backbone=False,
        )

    all_results["C_from_scratch"] = run_config(
        "C: From scratch (no pretraining)",
        dataset, labels, build_scratch, device,
        epochs=args.epochs, lr=3e-4, batch_size=args.batch_size,
        n_folds=args.folds,
    )

    # Config D: Smaller from scratch (2 layers)
    def build_small_scratch():
        predictor = JEPAPredictor(
            d_model=COMMON_DIM, n_heads=8, n_layers=2,
            dim_feedforward=COMMON_DIM * 2,
        )
        video_proj, audio_proj = make_projectors(from_checkpoint=False)
        return JEPAClassifyModel(
            predictor, video_proj, audio_proj,
            n_classes=7, freeze_backbone=False,
        )

    all_results["D_small_scratch"] = run_config(
        "D: Small predictor from scratch (2 layers)",
        dataset, labels, build_small_scratch, device,
        epochs=args.epochs, lr=3e-4, batch_size=args.batch_size,
        n_folds=args.folds,
    )

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"\n{'Config':<30s} {'Trainable':>10s} {'Accuracy':>10s} {'Macro-F1':>10s} {'Time':>8s}")
    print("-" * 72)
    for name, res in all_results.items():
        print(
            f"{name:<30s} {res['trainable_params']:>10,d} {res['accuracy']:>10.4f} "
            f"{res['macro_f1']:>10.4f} {res['elapsed_seconds']:>7.1f}s"
        )

    # Save
    results_path = output_dir / "results.json"
    results_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved: {results_path}")


if __name__ == "__main__":
    main()
