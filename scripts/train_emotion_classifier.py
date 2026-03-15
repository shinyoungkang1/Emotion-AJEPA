"""
Train emotion classifiers on top of frozen Gemini embeddings.

Runs 5 configs:
  A) Linear probe (baseline)
  B) MLP (2-layer)
  C) Small transformer (token_dim=128, 1 layer, 2 heads)
  D) Medium transformer (token_dim=256, 1 layer, 4 heads)
  E) Bigger transformer (token_dim=256, 2 layers, 4 heads)

Uses stratified 5-fold CV. Reports accuracy, macro-F1, and confusion matrices.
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
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.vertex_smoke import load_embedding_rows

EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}
SEED = 42


# ── Models ───────────────────────────────────────────────────────────

class LinearProbe(nn.Module):
    """Baseline: single linear layer."""
    def __init__(self, embed_dim=3072, n_classes=7):
        super().__init__()
        self.linear = nn.Linear(embed_dim, n_classes)

    def forward(self, x):
        return self.linear(x)


class MLPClassifier(nn.Module):
    """2-layer MLP with dropout."""
    def __init__(self, embed_dim=3072, hidden_dim=256, n_classes=7, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class EmotionTransformer(nn.Module):
    """Transformer classifier on top of frozen embeddings."""
    def __init__(
        self,
        embed_dim=3072,
        n_tokens=12,
        n_heads=4,
        n_layers=1,
        dim_feedforward=None,
        n_classes=7,
        dropout=0.1,
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.token_dim = embed_dim // n_tokens

        if dim_feedforward is None:
            dim_feedforward = self.token_dim * 2

        # Learnable position embedding
        self.pos_embed = nn.Parameter(torch.randn(1, n_tokens, self.token_dim) * 0.02)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.token_dim,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(self.token_dim),
            nn.Linear(self.token_dim, n_classes),
        )

    def forward(self, x):
        batch_size = x.shape[0]
        # Reshape: (batch, 3072) → (batch, n_tokens, token_dim)
        x = x.view(batch_size, self.n_tokens, self.token_dim)
        # Add position info
        x = x + self.pos_embed
        # Self-attention
        x = self.transformer(x)
        # Mean pool over tokens
        x = x.mean(dim=1)
        # Classify
        return self.head(x)


# ── Training ─────────────────────────────────────────────────────────

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in dataloader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        correct += (logits.argmax(dim=1) == y_batch).sum().item()
        total += len(y_batch)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        logits = model(X_batch)
        preds = logits.argmax(dim=1).cpu()
        all_preds.append(preds)
        all_labels.append(y_batch)

    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── Configs ──────────────────────────────────────────────────────────

CONFIGS = {
    "A_linear_probe": {
        "factory": lambda: LinearProbe(),
        "lr": 1e-3,
        "epochs": 50,
        "batch_size": 64,
    },
    "B_mlp": {
        "factory": lambda: MLPClassifier(hidden_dim=256, dropout=0.3),
        "lr": 1e-3,
        "epochs": 80,
        "batch_size": 64,
    },
    "C_transformer_small": {
        "factory": lambda: EmotionTransformer(
            n_tokens=24, n_heads=2, n_layers=1, dropout=0.2,
        ),
        "lr": 5e-4,
        "epochs": 80,
        "batch_size": 64,
    },
    "D_transformer_medium": {
        "factory": lambda: EmotionTransformer(
            n_tokens=12, n_heads=4, n_layers=1, dropout=0.2,
        ),
        "lr": 5e-4,
        "epochs": 80,
        "batch_size": 64,
    },
    "E_transformer_large": {
        "factory": lambda: EmotionTransformer(
            n_tokens=12, n_heads=4, n_layers=2, dropout=0.2,
        ),
        "lr": 3e-4,
        "epochs": 100,
        "batch_size": 64,
    },
}


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="artifacts/experiments/full/embeddings.jsonl",
        help="Embeddings JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/experiments/full/training",
        help="Output directory for results.",
    )
    parser.add_argument(
        "--modality",
        default=None,
        help="Filter to a specific modality (audio, video). Default: all.",
    )
    parser.add_argument(
        "--configs",
        default=None,
        help="Comma-separated config names to run (e.g., A_linear_probe,D_transformer_medium).",
    )
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name()}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load data
    print(f"\nLoading embeddings from {args.input}...")
    rows = load_embedding_rows(args.input)

    # Deduplicate
    seen = set()
    clean_rows = []
    for r in rows:
        key = (r["sample_id"], r["modality"])
        if key not in seen:
            seen.add(key)
            if r.get("label") in EMOTIONS:
                if args.modality is None or r["modality"] == args.modality:
                    clean_rows.append(r)

    print(f"Samples: {len(clean_rows)}")
    mod_counts = Counter(r["modality"] for r in clean_rows)
    label_counts = Counter(r["label"] for r in clean_rows)
    print(f"  Modalities: {dict(mod_counts)}")
    print(f"  Labels: {dict(sorted(label_counts.items()))}")

    X = np.array([r["embedding"] for r in clean_rows], dtype=np.float32)
    y = np.array([EMOTION_TO_IDX[r["label"]] for r in clean_rows], dtype=np.int64)
    y_names = np.array([r["label"] for r in clean_rows])

    # Select configs
    if args.configs:
        config_names = [c.strip() for c in args.configs.split(",")]
    else:
        config_names = list(CONFIGS.keys())

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for config_name in config_names:
        config = CONFIGS[config_name]
        model_sample = config["factory"]()
        n_params = count_params(model_sample)
        del model_sample

        print(f"\n{'='*70}")
        print(f"Config: {config_name}  ({n_params:,} params)")
        print(f"{'='*70}")

        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
        fold_preds = np.empty_like(y)
        fold_train_accs = []
        fold_val_accs = []
        start_time = time.time()

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train = torch.tensor(X[train_idx])
            y_train = torch.tensor(y[train_idx])
            X_val = torch.tensor(X[val_idx])
            y_val = torch.tensor(y[val_idx])

            train_loader = DataLoader(
                TensorDataset(X_train, y_train),
                batch_size=config["batch_size"],
                shuffle=True,
            )
            val_loader = DataLoader(
                TensorDataset(X_val, y_val),
                batch_size=config["batch_size"],
            )

            model = config["factory"]().to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config["lr"], weight_decay=0.01
            )
            criterion = nn.CrossEntropyLoss()

            # Learning rate scheduler: reduce on plateau
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=config["epochs"]
            )

            best_val_acc = 0.0
            best_state = None

            for epoch in range(config["epochs"]):
                train_loss, train_acc = train_one_epoch(
                    model, train_loader, criterion, optimizer, device
                )
                scheduler.step()

                # Quick val check
                preds, labels = evaluate(model, val_loader, device)
                val_acc = (preds == labels).mean()

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

            # Restore best model and get final predictions
            model.load_state_dict(best_state)
            preds, labels = evaluate(model, val_loader, device)
            fold_preds[val_idx] = preds
            fold_train_accs.append(train_acc)
            fold_val_accs.append(best_val_acc)

            print(
                f"  Fold {fold_idx+1}/{args.folds}: "
                f"train_acc={train_acc:.3f}  val_acc={best_val_acc:.3f}"
            )

        elapsed = time.time() - start_time
        overall_acc = (fold_preds == y).mean()
        report = classification_report(
            y_names, np.array(EMOTIONS)[fold_preds],
            labels=EMOTIONS, output_dict=True, zero_division=0,
        )
        macro_f1 = report["macro avg"]["f1-score"]

        print(f"\n  OVERALL: accuracy={overall_acc:.4f}  macro_f1={macro_f1:.4f}  ({elapsed:.1f}s)")

        # Confusion matrix
        cm = confusion_matrix(y, fold_preds, labels=list(range(7)))
        print(f"\n  {'':>12s} | " + " | ".join(f"{e:>8s}" for e in EMOTIONS))
        print(f"  " + "-" * 90)
        for i, actual in enumerate(EMOTIONS):
            cells = []
            for j in range(7):
                c = cm[i][j]
                mark = f"[{c}]" if i == j and c else (str(c) if c else ".")
                cells.append(f"{mark:>8s}")
            print(f"  {actual:>12s} | " + " | ".join(cells))

        # Per-class
        print()
        for emotion in EMOTIONS:
            stats = report[emotion]
            print(
                f"  {emotion:>12s}: precision={stats['precision']:.3f}  "
                f"recall={stats['recall']:.3f}  f1={stats['f1-score']:.3f}"
            )

        all_results[config_name] = {
            "params": n_params,
            "accuracy": round(float(overall_acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "mean_train_acc": round(float(np.mean(fold_train_accs)), 4),
            "elapsed_seconds": round(elapsed, 1),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
        }

    # ── Summary ──────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"\n{'Config':<28s} {'Params':>10s} {'Accuracy':>10s} {'Macro-F1':>10s} {'Time':>8s}")
    print("-" * 70)
    for name, res in all_results.items():
        print(
            f"{name:<28s} {res['params']:>10,d} {res['accuracy']:>10.4f} "
            f"{res['macro_f1']:>10.4f} {res['elapsed_seconds']:>7.1f}s"
        )

    # Save
    suffix = f"_{args.modality}" if args.modality else "_all"
    results_path = output_dir / f"results{suffix}.json"
    results_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved: {results_path}")


if __name__ == "__main__":
    main()
