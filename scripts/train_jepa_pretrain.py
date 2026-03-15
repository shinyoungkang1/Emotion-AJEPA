"""
Self-supervised pretraining for multimodal JEPA.

Masks ~50% of tokens in the [video, audio] x [timesteps] grid,
trains a transformer predictor to reconstruct masked embeddings.
Loss: Smooth L1 between predicted and actual frozen encoder features.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.jepa_model import (
    COMMON_DIM,
    JEPADataset,
    JEPAMasking,
    JEPAPredictor,
    JEPAWithProjection,
)


def collate_fn(batch):
    return {
        "video_raw": torch.stack([b["video_raw"] for b in batch]),
        "audio_raw": torch.stack([b["audio_raw"] for b in batch]),
        "valid": torch.stack([b["valid"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
    }


def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in dataloader:
        video_raw = batch["video_raw"].to(device)
        audio_raw = batch["audio_raw"].to(device)
        valid = batch["valid"].to(device)
        mask = batch["mask"].to(device)

        predictions, features = model(video_raw, audio_raw, mask, valid)

        # Loss: only on masked + valid positions
        loss_mask = mask & valid  # (B, 2, T)

        if loss_mask.any():
            loss_mask_expanded = loss_mask.unsqueeze(-1).expand_as(predictions)
            pred_masked = predictions[loss_mask_expanded].view(-1, COMMON_DIM)
            # Use detached features as targets (predict frozen representations)
            target_masked = features.detach()[loss_mask_expanded].view(-1, COMMON_DIM)
            loss = nn.functional.smooth_l1_loss(pred_masked, target_masked)
        else:
            loss = torch.tensor(0.0, device=device, requires_grad=True)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in dataloader:
        video_raw = batch["video_raw"].to(device)
        audio_raw = batch["audio_raw"].to(device)
        valid = batch["valid"].to(device)
        mask = batch["mask"].to(device)

        predictions, features = model(video_raw, audio_raw, mask, valid)

        loss_mask = mask & valid

        if loss_mask.any():
            loss_mask_expanded = loss_mask.unsqueeze(-1).expand_as(predictions)
            pred_masked = predictions[loss_mask_expanded].view(-1, COMMON_DIM)
            target_masked = features[loss_mask_expanded].view(-1, COMMON_DIM)
            loss = nn.functional.smooth_l1_loss(pred_masked, target_masked)
        else:
            loss = torch.tensor(0.0, device=device)

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-dir", default="artifacts/jepa_features")
    parser.add_argument("--output-dir", default="artifacts/jepa_pretrain")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--mask-ratio", type=float, default=0.5)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--save-every", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name()}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dataset with masking
    masking = JEPAMasking(mask_ratio=args.mask_ratio)
    dataset = JEPADataset(
        feature_dir=args.feature_dir,
        masking=masking,
    )

    print(f"\nDataset: {len(dataset)} samples")

    # Split into train/val
    n_val = max(1, int(len(dataset) * args.val_split))
    n_train = len(dataset) - n_val
    train_dataset, val_dataset = random_split(
        dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    print(f"  Train: {n_train}")
    print(f"  Val: {n_val}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True,
    )

    # Model: predictor + learnable projections
    predictor = JEPAPredictor(
        d_model=COMMON_DIM,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dim_feedforward=COMMON_DIM * 2,
        dropout=0.1,
    )
    model = JEPAWithProjection(predictor).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_pred = sum(p.numel() for p in predictor.parameters())
    n_proj = sum(p.numel() for p in model.video_proj.parameters()) + \
             sum(p.numel() for p in model.audio_proj.parameters())
    print(f"\nPredictor: {n_pred:,} params")
    print(f"Projectors: {n_proj:,} params")
    print(f"Total trainable: {n_params:,} params")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    print(f"\nTraining for {args.epochs} epochs...")
    best_val_loss = float("inf")
    history = []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = validate(model, val_loader, device)
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "lr": round(lr, 8),
        })

        improved = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch,
                "predictor_state_dict": model.predictor.state_dict(),
                "video_proj_state_dict": model.video_proj.state_dict(),
                "audio_proj_state_dict": model.audio_proj.state_dict(),
                "val_loss": val_loss,
            }, output_dir / "best_model.pt")
            improved = " *"

        if epoch % 5 == 0 or epoch == 1:
            elapsed = time.time() - start
            print(
                f"  Epoch {epoch:3d}/{args.epochs}: "
                f"train={train_loss:.6f}  val={val_loss:.6f}  "
                f"lr={lr:.2e}  [{elapsed:.0f}s]{improved}"
            )

        # Periodic checkpoint
        if epoch % args.save_every == 0:
            torch.save({
                "epoch": epoch,
                "predictor_state_dict": model.predictor.state_dict(),
                "video_proj_state_dict": model.video_proj.state_dict(),
                "audio_proj_state_dict": model.audio_proj.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
            }, output_dir / f"checkpoint_epoch{epoch}.pt")

    elapsed = time.time() - start
    print(f"\nDone in {elapsed / 60:.1f} minutes")
    print(f"Best val loss: {best_val_loss:.6f}")

    # Save history
    with open(output_dir / "pretrain_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Saved history to {output_dir / 'pretrain_history.json'}")


if __name__ == "__main__":
    main()
