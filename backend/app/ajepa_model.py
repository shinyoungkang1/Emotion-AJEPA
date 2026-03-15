"""
A-JEPA: Audio Joint-Embedding Predictive Architecture.

Trains a ViT encoder FROM SCRATCH on audio spectrograms using JEPA
self-supervised learning. Unlike our previous approach (frozen encoders),
this learns emotion-relevant representations directly.

Architecture:
  Raw audio -> Mel spectrogram -> Patch embedding -> ViT-Small encoder
  Multi-block masking (~75%) separates context vs target patches
  Predictor network predicts target encoder representations at masked positions
  Target encoder = EMA of online encoder (tau: 0.996 -> 1.0)

Key dimensions:
  Mel spectrogram: (1, 128, 512) = 128 mel bins x 512 time frames (5.12s)
  Patches: 16x16 -> 8 freq x 32 time = 256 patches
  Encoder: ViT-Small (embed_dim=384, depth=12, heads=6, ~22M params)
  Predictor: 6 layers, 384 dim
"""
from __future__ import annotations

import copy
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset

# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 160  # 10ms at 16kHz
TARGET_FRAMES = 512  # 5.12 seconds
PATCH_SIZE = 16
FREQ_PATCHES = N_MELS // PATCH_SIZE  # 8
TIME_PATCHES = TARGET_FRAMES // PATCH_SIZE  # 32
N_PATCHES = FREQ_PATCHES * TIME_PATCHES  # 256

EMBED_DIM = 384
ENCODER_DEPTH = 12
ENCODER_HEADS = 6
PREDICTOR_DEPTH = 6
PREDICTOR_HEADS = 6

MASK_RATIO = 0.75
N_MASK_BLOCKS = 4

EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
LABEL_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}


# ──────────────────────────────────────────────────────────────────────
# Audio Preprocessing
# ──────────────────────────────────────────────────────────────────────
class MelSpectrogramTransform(nn.Module):
    """Converts raw waveform to log-mel spectrogram, padded/cropped to fixed size."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        n_mels: int = N_MELS,
        target_frames: int = TARGET_FRAMES,
    ):
        super().__init__()
        self.target_frames = target_frames
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (samples,) or (1, samples)
        Returns:
            (1, N_MELS, TARGET_FRAMES) log-mel spectrogram
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        mel = self.mel_spec(waveform)  # (1, N_MELS, T)
        mel = torch.log(mel + 1e-6)

        # Pad or crop to target_frames
        T = mel.shape[-1]
        if T < self.target_frames:
            mel = F.pad(mel, (0, self.target_frames - T))
        elif T > self.target_frames:
            mel = mel[..., :self.target_frames]

        return mel  # (1, N_MELS, TARGET_FRAMES)


def normalize_spectrogram(mel: torch.Tensor) -> torch.Tensor:
    """Per-sample mean/std normalization."""
    mean = mel.mean()
    std = mel.std().clamp(min=1e-6)
    return (mel - mean) / std


# ──────────────────────────────────────────────────────────────────────
# Patch Embedding
# ──────────────────────────────────────────────────────────────────────
class PatchEmbed(nn.Module):
    """Convert mel spectrogram to patch tokens via Conv2d."""

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: int = PATCH_SIZE,
        embed_dim: int = EMBED_DIM,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, N_MELS, TARGET_FRAMES)
        Returns:
            (B, N_PATCHES, EMBED_DIM) patch tokens
        """
        x = self.proj(x)  # (B, D, F_patches, T_patches)
        x = x.flatten(2).transpose(1, 2)  # (B, N_PATCHES, D)
        return x


# ──────────────────────────────────────────────────────────────────────
# ViT Encoder (ViT-Small)
# ──────────────────────────────────────────────────────────────────────
class ViTEncoder(nn.Module):
    """
    Vision Transformer encoder for audio spectrograms.

    ViT-Small: embed_dim=384, depth=12, heads=6, ~22M params.
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        depth: int = ENCODER_DEPTH,
        num_heads: int = ENCODER_HEADS,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        n_patches: int = N_PATCHES,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_patches = n_patches

        self.patch_embed = PatchEmbed(embed_dim=embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.norm_pre = nn.LayerNorm(embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        self.norm = nn.LayerNorm(embed_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_full(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Encode all patches (no masking). Used by target encoder.

        Args:
            mel: (B, 1, N_MELS, TARGET_FRAMES)
        Returns:
            (B, N_PATCHES, EMBED_DIM) encoded representations
        """
        x = self.patch_embed(mel)  # (B, N, D)
        x = x + self.pos_embed
        x = self.norm_pre(x)
        x = self.blocks(x)
        x = self.norm(x)
        return x

    def forward_visible(
        self, mel: torch.Tensor, visible_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode only visible (unmasked) patches. Used by online encoder.

        Args:
            mel: (B, 1, N_MELS, TARGET_FRAMES)
            visible_indices: (B, N_visible) indices of visible patches
        Returns:
            (B, N_visible, EMBED_DIM) encoded representations
        """
        B = mel.shape[0]
        x = self.patch_embed(mel)  # (B, N, D)
        x = x + self.pos_embed

        # Gather visible patches
        N_vis = visible_indices.shape[1]
        idx = visible_indices.unsqueeze(-1).expand(B, N_vis, self.embed_dim)
        x = torch.gather(x, dim=1, index=idx)  # (B, N_vis, D)

        x = self.norm_pre(x)
        x = self.blocks(x)
        x = self.norm(x)
        return x

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.forward_full(mel)


# ──────────────────────────────────────────────────────────────────────
# EMA Target Encoder
# ──────────────────────────────────────────────────────────────────────
class EMAEncoder:
    """
    Exponential Moving Average of the online encoder.

    Provides stable target representations. Not trained by gradients.
    tau schedule: 0.996 -> 1.0 (cosine) over training.
    """

    def __init__(
        self,
        online_encoder: ViTEncoder,
        tau_base: float = 0.996,
        tau_final: float = 1.0,
    ):
        self.target_encoder = copy.deepcopy(online_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.tau_base = tau_base
        self.tau_final = tau_final

    def update(self, online_encoder: ViTEncoder, progress: float):
        """
        Update target encoder via EMA.

        Args:
            online_encoder: current online encoder
            progress: training progress in [0, 1] (for tau schedule)
        """
        tau = self.tau_final - (self.tau_final - self.tau_base) * (
            math.cos(math.pi * progress) + 1
        ) / 2
        with torch.no_grad():
            for p_target, p_online in zip(
                self.target_encoder.parameters(),
                online_encoder.parameters(),
            ):
                p_target.data.mul_(tau).add_(p_online.data, alpha=1 - tau)

    @torch.no_grad()
    def encode(self, mel: torch.Tensor) -> torch.Tensor:
        """Encode all patches through target encoder."""
        self.target_encoder.eval()
        return self.target_encoder.forward_full(mel)


# ──────────────────────────────────────────────────────────────────────
# Predictor Network
# ──────────────────────────────────────────────────────────────────────
class AJEPAPredictor(nn.Module):
    """
    Predictor that takes visible encoder outputs + mask tokens,
    and predicts target representations at masked positions.
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        depth: int = PREDICTOR_DEPTH,
        num_heads: int = PREDICTOR_HEADS,
        mlp_ratio: float = 4.0,
        n_patches: int = N_PATCHES,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_patches = n_patches

        # Positional embeddings for all positions (shared with encoder positions)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        self.norm = nn.LayerNorm(embed_dim)
        self.pred_proj = nn.Linear(embed_dim, embed_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        visible_encodings: torch.Tensor,
        visible_indices: torch.Tensor,
        masked_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            visible_encodings: (B, N_vis, D) encoder output for visible patches
            visible_indices: (B, N_vis) indices of visible patches
            masked_indices: (B, N_mask) indices of masked patches
        Returns:
            (B, N_mask, D) predicted representations for masked patches
        """
        B = visible_encodings.shape[0]
        N_vis = visible_indices.shape[1]
        N_mask = masked_indices.shape[1]
        D = self.embed_dim

        # Add positional embeddings to visible tokens
        vis_pos = torch.gather(
            self.pos_embed.expand(B, -1, -1), dim=1,
            index=visible_indices.unsqueeze(-1).expand(B, N_vis, D),
        )
        visible_tokens = visible_encodings + vis_pos

        # Create mask tokens with positional embeddings
        mask_pos = torch.gather(
            self.pos_embed.expand(B, -1, -1), dim=1,
            index=masked_indices.unsqueeze(-1).expand(B, N_mask, D),
        )
        mask_tokens = self.mask_token.expand(B, N_mask, D) + mask_pos

        # Concatenate: [visible_tokens, mask_tokens]
        tokens = torch.cat([visible_tokens, mask_tokens], dim=1)  # (B, N_vis+N_mask, D)

        # Run through transformer
        tokens = self.blocks(tokens)
        tokens = self.norm(tokens)

        # Extract predictions for masked positions (last N_mask tokens)
        predictions = tokens[:, N_vis:, :]  # (B, N_mask, D)
        predictions = self.pred_proj(predictions)

        return predictions


# ──────────────────────────────────────────────────────────────────────
# Multi-Block Masking
# ──────────────────────────────────────────────────────────────────────
class MultiBlockMasking:
    """
    Generates multi-block contiguous masks on the 2D patch grid.

    Creates N_MASK_BLOCKS rectangular blocks in the (freq, time) grid,
    targeting ~75% total masking. Blocks are contiguous in both dimensions,
    which forces the model to learn structured audio representations.
    """

    def __init__(
        self,
        freq_patches: int = FREQ_PATCHES,
        time_patches: int = TIME_PATCHES,
        n_blocks: int = N_MASK_BLOCKS,
        mask_ratio: float = MASK_RATIO,
    ):
        self.freq_patches = freq_patches
        self.time_patches = time_patches
        self.n_blocks = n_blocks
        self.mask_ratio = mask_ratio
        self.n_patches = freq_patches * time_patches

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            visible_indices: (N_visible,) sorted indices of visible patches
            masked_indices: (N_masked,) sorted indices of masked patches
        """
        target_masked = int(self.n_patches * self.mask_ratio)

        mask_2d = torch.zeros(self.freq_patches, self.time_patches, dtype=torch.bool)

        # Generate blocks until we reach target masking
        attempts = 0
        while mask_2d.sum() < target_masked and attempts < 100:
            # Random block size: cover roughly target_masked/n_blocks patches per block
            patches_per_block = target_masked // self.n_blocks
            aspect_ratio = random.uniform(0.3, 3.0)

            block_area = max(1, patches_per_block)
            block_h = max(1, min(self.freq_patches, int(math.sqrt(block_area / aspect_ratio))))
            block_w = max(1, min(self.time_patches, int(block_area / block_h)))

            # Random position
            f_start = random.randint(0, self.freq_patches - block_h)
            t_start = random.randint(0, self.time_patches - block_w)

            mask_2d[f_start:f_start + block_h, t_start:t_start + block_w] = True
            attempts += 1

        # Convert 2D mask to 1D indices (row-major: patch_idx = f * time_patches + t)
        flat_mask = mask_2d.flatten()  # (N_PATCHES,)

        # Ensure we don't mask everything
        if flat_mask.sum() >= self.n_patches:
            # Keep at least 10% visible
            min_visible = max(1, self.n_patches // 10)
            masked_positions = flat_mask.nonzero(as_tuple=True)[0]
            keep = masked_positions[torch.randperm(len(masked_positions))[:min_visible]]
            flat_mask[keep] = False

        masked_indices = flat_mask.nonzero(as_tuple=True)[0]
        visible_indices = (~flat_mask).nonzero(as_tuple=True)[0]

        return visible_indices, masked_indices


# ──────────────────────────────────────────────────────────────────────
# Full A-JEPA Model
# ──────────────────────────────────────────────────────────────────────
class AJEPA(nn.Module):
    """
    Full A-JEPA model for self-supervised pretraining.

    Components:
      - Online encoder (ViT-Small): encodes visible patches
      - Target encoder (EMA): encodes all patches -> provides targets
      - Predictor: predicts target representations at masked positions
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        encoder_depth: int = ENCODER_DEPTH,
        encoder_heads: int = ENCODER_HEADS,
        predictor_depth: int = PREDICTOR_DEPTH,
        predictor_heads: int = PREDICTOR_HEADS,
        tau_base: float = 0.996,
    ):
        super().__init__()

        self.encoder = ViTEncoder(
            embed_dim=embed_dim,
            depth=encoder_depth,
            num_heads=encoder_heads,
        )
        self.predictor = AJEPAPredictor(
            embed_dim=embed_dim,
            depth=predictor_depth,
            num_heads=predictor_heads,
        )

        # Target encoder as a registered module (not trained by optimizer)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.tau_base = tau_base
        self.tau_final = 1.0

    def forward(
        self,
        mel: torch.Tensor,
        visible_indices: torch.Tensor,
        masked_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            mel: (B, 1, N_MELS, TARGET_FRAMES) log-mel spectrogram
            visible_indices: (B, N_vis) indices of visible patches
            masked_indices: (B, N_mask) indices of masked patches
        Returns:
            predictions: (B, N_mask, D) predicted representations
            targets: (B, N_mask, D) target representations (detached)
        """
        B = mel.shape[0]
        D = self.encoder.embed_dim

        # Online encoder: encode only visible patches
        visible_encodings = self.encoder.forward_visible(mel, visible_indices)

        # Target encoder: encode all patches (no gradient)
        with torch.no_grad():
            self.target_encoder.eval()
            target_all = self.target_encoder.forward_full(mel)  # (B, N_PATCHES, D)

        # Extract targets at masked positions
        N_mask = masked_indices.shape[1]
        idx = masked_indices.unsqueeze(-1).expand(B, N_mask, D)
        targets = torch.gather(target_all, dim=1, index=idx)  # (B, N_mask, D)

        # Predictor: predict masked representations
        predictions = self.predictor(visible_encodings, visible_indices, masked_indices)

        return predictions, targets.detach()

    def update_target_encoder(self, progress: float):
        """Update EMA target encoder. Call after each optimizer step."""
        tau = self.tau_final - (self.tau_final - self.tau_base) * (
            math.cos(math.pi * progress) + 1
        ) / 2
        with torch.no_grad():
            for p_target, p_online in zip(
                self.target_encoder.parameters(),
                self.encoder.parameters(),
            ):
                p_target.data.mul_(tau).add_(p_online.data, alpha=1 - tau)


# ──────────────────────────────────────────────────────────────────────
# Dataset for A-JEPA pretraining
# ──────────────────────────────────────────────────────────────────────
class AJEPAPretrainDataset(Dataset):
    """
    Dataset for A-JEPA pretraining. Loads raw audio files and returns
    mel spectrograms. Works with any audio dataset (no labels needed).

    Expects a list of audio file paths.
    """

    def __init__(
        self,
        audio_paths: list[str | Path],
        sample_rate: int = SAMPLE_RATE,
        target_duration: float = 5.12,  # seconds
        augment: bool = True,
    ):
        self.audio_paths = [str(p) for p in audio_paths]
        self.sample_rate = sample_rate
        self.target_samples = int(target_duration * sample_rate)
        self.augment = augment
        self.mel_transform = MelSpectrogramTransform()

    def __len__(self):
        return len(self.audio_paths)

    def _load_audio(self, path: str) -> torch.Tensor | None:
        """Load audio file and return waveform at target sample rate."""
        try:
            import av
            container = av.open(path)
            if not container.streams.audio:
                container.close()
                return None
            stream = container.streams.audio[0]
            sr = stream.sample_rate

            import numpy as np
            frames = []
            for frame in container.decode(audio=0):
                arr = frame.to_ndarray()
                frames.append(arr)
            container.close()

            if not frames:
                return None

            audio = np.concatenate(frames, axis=1)
            waveform = torch.from_numpy(audio).float()

            # Mono
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)

            # Resample if needed
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = resampler(waveform)

            return waveform.squeeze(0)  # (samples,)
        except Exception:
            return None

    def _crop_or_pad(self, waveform: torch.Tensor) -> torch.Tensor:
        """Crop or pad waveform to target length, with random offset if augmenting."""
        n = waveform.shape[0]
        if n > self.target_samples:
            if self.augment:
                start = random.randint(0, n - self.target_samples)
            else:
                start = 0
            waveform = waveform[start:start + self.target_samples]
        elif n < self.target_samples:
            waveform = F.pad(waveform, (0, self.target_samples - n))
        return waveform

    def __getitem__(self, idx):
        waveform = self._load_audio(self.audio_paths[idx])
        if waveform is None or waveform.shape[0] < 1600:  # < 0.1s
            # Return silence as fallback
            waveform = torch.zeros(self.target_samples)

        waveform = self._crop_or_pad(waveform)

        # Optional augmentation: slight gain variation
        if self.augment:
            gain = random.uniform(0.8, 1.2)
            waveform = waveform * gain

        mel = self.mel_transform(waveform)  # (1, N_MELS, TARGET_FRAMES)
        mel = normalize_spectrogram(mel)

        return {"mel": mel, "path": self.audio_paths[idx]}


class AJEPAClassifyDataset(Dataset):
    """
    Dataset for emotion classification using A-JEPA encoder.
    Loads audio files with emotion labels.
    """

    def __init__(
        self,
        audio_paths: list[str | Path],
        labels: list[int],
        sample_rate: int = SAMPLE_RATE,
        target_duration: float = 5.12,
    ):
        assert len(audio_paths) == len(labels)
        self.audio_paths = [str(p) for p in audio_paths]
        self.labels = labels
        self.sample_rate = sample_rate
        self.target_samples = int(target_duration * sample_rate)
        self.mel_transform = MelSpectrogramTransform()

    def __len__(self):
        return len(self.audio_paths)

    def _load_audio(self, path: str) -> torch.Tensor | None:
        try:
            import av
            container = av.open(path)
            if not container.streams.audio:
                container.close()
                return None
            stream = container.streams.audio[0]
            sr = stream.sample_rate

            import numpy as np
            frames = []
            for frame in container.decode(audio=0):
                arr = frame.to_ndarray()
                frames.append(arr)
            container.close()

            if not frames:
                return None

            audio = np.concatenate(frames, axis=1)
            waveform = torch.from_numpy(audio).float()
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = resampler(waveform)
            return waveform.squeeze(0)
        except Exception:
            return None

    def __getitem__(self, idx):
        waveform = self._load_audio(self.audio_paths[idx])
        if waveform is None or waveform.shape[0] < 1600:
            waveform = torch.zeros(self.target_samples)

        n = waveform.shape[0]
        if n > self.target_samples:
            waveform = waveform[:self.target_samples]
        elif n < self.target_samples:
            waveform = F.pad(waveform, (0, self.target_samples - n))

        mel = self.mel_transform(waveform)
        mel = normalize_spectrogram(mel)

        return {"mel": mel, "label": self.labels[idx]}


class CachedMelDataset(Dataset):
    """
    Dataset that loads pre-extracted mel spectrograms from .pt files.
    Much faster than decoding raw audio every epoch.
    """

    def __init__(self, mel_dir: str | Path, dataset_filter: str | None = None):
        self.mel_dir = Path(mel_dir)

        # Load manifest
        manifest_path = self.mel_dir / "manifest.jsonl"
        import json
        self.entries = []
        with open(manifest_path) as f:
            for line in f:
                entry = json.loads(line)
                if dataset_filter and entry["dataset"] != dataset_filter:
                    continue
                self.entries.append(entry)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        data = torch.load(entry["feature_path"], map_location="cpu", weights_only=False)
        return {"mel": data["mel"], "label": data["label_idx"]}


# ──────────────────────────────────────────────────────────────────────
# Classification head for downstream evaluation
# ──────────────────────────────────────────────────────────────────────
class AJEPAClassifier(nn.Module):
    """
    Emotion classifier using pretrained A-JEPA encoder.
    Freezes or fine-tunes the encoder, adds a classification head.
    """

    def __init__(
        self,
        encoder: ViTEncoder,
        n_classes: int = 7,
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        d = encoder.embed_dim

        if freeze_encoder:
            for p in encoder.parameters():
                p.requires_grad = False

        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(0.2),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d // 2, n_classes),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mel: (B, 1, N_MELS, TARGET_FRAMES)
        Returns:
            logits: (B, n_classes)
        """
        features = self.encoder.forward_full(mel)  # (B, N_PATCHES, D)
        pooled = features.mean(dim=1)  # (B, D) global average pooling
        return self.head(pooled)
