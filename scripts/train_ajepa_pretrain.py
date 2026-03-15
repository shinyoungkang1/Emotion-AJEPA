"""
A-JEPA self-supervised pretraining on audio spectrograms.

Trains a ViT-Small encoder from scratch using JEPA objectives:
  - Multi-block masking (~75% of patches masked)
  - Online encoder processes visible patches
  - EMA target encoder provides stable targets for masked patches
  - Predictor predicts target representations at masked positions
  - MSE loss between predictions and targets

Uses RAVDESS + MELD audio data for pretraining (no labels needed).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.ajepa_model import (
    AJEPA,
    AJEPAPretrainDataset,
    MultiBlockMasking,
    N_PATCHES,
    EMBED_DIM,
)


def collate_fn(batch):
    mels = torch.stack([b["mel"] for b in batch])
    return {"mel": mels}


def train_one_epoch(
    model: AJEPA,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    masking: MultiBlockMasking,
    device: torch.device,
    global_step: int,
    total_steps: int,
) -> tuple[float, int]:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in dataloader:
        mel = batch["mel"].to(device)  # (B, 1, F, T)
        B = mel.shape[0]

        # Generate masks (same mask for all samples in batch for efficiency)
        visible_idx, masked_idx = masking()
        visible_idx = visible_idx.unsqueeze(0).expand(B, -1).to(device)
        masked_idx = masked_idx.unsqueeze(0).expand(B, -1).to(device)

        # Forward
        predictions, targets = model(mel, visible_idx, masked_idx)

        # MSE loss
        loss = nn.functional.mse_loss(predictions, targets)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        # Update EMA target encoder
        progress = global_step / max(1, total_steps)
        model.update_target_encoder(progress)

        total_loss += loss.item()
        n_batches += 1
        global_step += 1

    avg_loss = total_loss / max(1, n_batches)
    return avg_loss, global_step


@torch.no_grad()
def evaluate(
    model: AJEPA,
    dataloader: DataLoader,
    masking: MultiBlockMasking,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in dataloader:
        mel = batch["mel"].to(device)
        B = mel.shape[0]

        visible_idx, masked_idx = masking()
        visible_idx = visible_idx.unsqueeze(0).expand(B, -1).to(device)
        masked_idx = masked_idx.unsqueeze(0).expand(B, -1).to(device)

        predictions, targets = model(mel, visible_idx, masked_idx)
        loss = nn.functional.mse_loss(predictions, targets)

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(1, n_batches)


def collect_audio_paths(data_root: Path) -> list[str]:
    """Collect all audio paths from RAVDESS and MELD manifests."""
    paths = []

    # RAVDESS manifest
    ravdess_manifest = data_root / "curated" / "ravdess.jsonl"
    if ravdess_manifest.exists():
        with open(ravdess_manifest) as f:
            for line in f:
                entry = json.loads(line)
                audio_path = entry["modality_paths"].get("audio")
                if audio_path:
                    full_path = str(data_root.parent / audio_path)
                    paths.append(full_path)

    # MELD manifest
    meld_manifest = data_root / "curated" / "meld.jsonl"
    if meld_manifest.exists():
        with open(meld_manifest) as f:
            for line in f:
                entry = json.loads(line)
                audio_path = entry["modality_paths"].get("audio")
                if audio_path:
                    full_path = str(data_root.parent / audio_path)
                    paths.append(full_path)

    return paths


def main():
    parser = argparse.ArgumentParser(description="A-JEPA self-supervised pretraining")
    parser.add_argument("--data-dir", default="data", help="Data root directory")
    parser.add_argument("--output-dir", default="artifacts/ajepa_pretrain")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--val-split", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name()}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect audio paths
    data_root = Path(args.data_dir)
    audio_paths = collect_audio_paths(data_root)
    print(f"\nFound {len(audio_paths)} audio files")

    if not audio_paths:
        print("ERROR: No audio files found. Check --data-dir path.")
        sys.exit(1)

    # Split into train/val
    n_val = max(1, int(len(audio_paths) * args.val_split))
    n_train = len(audio_paths) - n_val

    # Deterministic split
    rng = torch.Generator().manual_seed(42)
    indices = torch.randperm(len(audio_paths), generator=rng).tolist()
    train_paths = [audio_paths[i] for i in indices[:n_train]]
    val_paths = [audio_paths[i] for i in indices[n_train:]]

    print(f"  Train: {len(train_paths)}")
    print(f"  Val: {len(val_paths)}")

    train_dataset = AJEPAPretrainDataset(train_paths, augment=True)
    val_dataset = AJEPAPretrainDataset(val_paths, augment=False)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True,
    )

    # Build model
    model = AJEPA().to(device)

    n_encoder = sum(p.numel() for p in model.encoder.parameters())
    n_predictor = sum(p.numel() for p in model.predictor.parameters())
    n_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nEncoder: {n_encoder:,} params")
    print(f"Predictor: {n_predictor:,} params")
    print(f"Total trainable: {n_total:,} params")

    # Masking
    masking = MultiBlockMasking()

    # Optimizer with warmup + cosine decay
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95),
    )

    # LR schedule: linear warmup + cosine decay
    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")

    # Resume from checkpoint
    if args.resume and Path(args.resume).exists():
        print(f"\nResuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.encoder.load_state_dict(ckpt["encoder_state_dict"])
        model.predictor.load_state_dict(ckpt["predictor_state_dict"])
        model.target_encoder.load_state_dict(ckpt["target_encoder_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt.get("global_step", 0)
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"  Resumed at epoch {start_epoch}, global_step={global_step}")

    # Training loop
    print(f"\nTraining for {args.epochs} epochs ({total_steps} steps)...")
    print(f"  Mask ratio: ~75% ({N_PATCHES} patches total)")
    print(f"  Warmup: {args.warmup_epochs} epochs ({warmup_steps} steps)")
    start_time = time.time()

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        train_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scheduler, masking, device,
            global_step, total_steps,
        )

        val_loss = evaluate(model, val_loader, masking, device)

        elapsed = time.time() - start_time
        epoch_time = time.time() - epoch_start
        lr = optimizer.param_groups[0]["lr"]

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        marker = " *" if is_best else ""
        if epoch % 5 == 0 or epoch < 5 or is_best or epoch == args.epochs - 1:
            print(
                f"  Epoch {epoch+1:>3d}/{args.epochs}: "
                f"train={train_loss:.6f}  val={val_loss:.6f}  "
                f"lr={lr:.2e}  [{epoch_time:.0f}s]{marker}"
            )

        # Save best model
        if is_best:
            save_dict = {
                "epoch": epoch,
                "global_step": global_step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
                "encoder_state_dict": model.encoder.state_dict(),
                "predictor_state_dict": model.predictor.state_dict(),
                "target_encoder_state_dict": model.target_encoder.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": {
                    "embed_dim": EMBED_DIM,
                    "n_patches": N_PATCHES,
                    "epochs": args.epochs,
                    "lr": args.lr,
                    "batch_size": args.batch_size,
                },
            }
            torch.save(save_dict, output_dir / "best_model.pt")

        # Periodic checkpoint
        if (epoch + 1) % 20 == 0:
            save_dict = {
                "epoch": epoch,
                "global_step": global_step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
                "encoder_state_dict": model.encoder.state_dict(),
                "predictor_state_dict": model.predictor.state_dict(),
                "target_encoder_state_dict": model.target_encoder.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }
            torch.save(save_dict, output_dir / f"checkpoint_epoch{epoch+1}.pt")

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time/60:.1f} minutes")
    print(f"Best val loss: {best_val_loss:.6f}")
    print(f"Saved: {output_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
