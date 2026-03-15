"""
Multimodal JEPA: self-supervised predictor that learns from
V-JEPA 2 (video) + Wav2Vec2 (audio) frozen features.

Architecture:
  - 2D token grid: [2 modalities] x [T timesteps] = up to 24 tokens
  - Random masking of ~50% tokens
  - Transformer predictor reconstructs masked token embeddings
  - Loss: Smooth L1 between predicted and actual embeddings
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset

COMMON_DIM = 512
T_MAX = 12
N_MODALITIES = 2  # video (row 0), audio (row 1)
MASK_RATIO = 0.5


class JEPAMasking:
    """Generates random masks for the 2 x T token grid."""

    def __init__(self, mask_ratio: float = MASK_RATIO):
        self.mask_ratio = mask_ratio

    def __call__(
        self, has_video: bool, has_audio: bool, length: int
    ) -> torch.Tensor:
        """
        Returns a boolean mask of shape (2, T_MAX).
        True = masked (to predict), False = visible (context).
        Only masks positions that actually have data.
        """
        mask = torch.zeros(N_MODALITIES, T_MAX, dtype=torch.bool)

        # Collect valid positions
        valid_positions = []
        if has_video:
            for t in range(length):
                valid_positions.append((0, t))
        if has_audio:
            for t in range(length):
                valid_positions.append((1, t))

        if len(valid_positions) < 2:
            return mask  # nothing to mask

        # Mask a fraction of valid positions
        n_mask = max(1, int(len(valid_positions) * self.mask_ratio))
        # Always keep at least one visible
        n_mask = min(n_mask, len(valid_positions) - 1)

        masked_positions = random.sample(valid_positions, n_mask)
        for m, t in masked_positions:
            mask[m, t] = True

        return mask


class JEPAPredictor(nn.Module):
    """
    Transformer predictor for multimodal JEPA.

    Takes visible token embeddings + positional info,
    predicts embeddings at masked positions.
    """

    def __init__(
        self,
        d_model: int = COMMON_DIM,
        n_heads: int = 8,
        n_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        t_max: int = T_MAX,
        n_modalities: int = N_MODALITIES,
    ):
        super().__init__()
        self.d_model = d_model
        self.t_max = t_max
        self.n_modalities = n_modalities

        # Learnable embeddings
        self.modality_embed = nn.Embedding(n_modalities, d_model)
        self.time_embed = nn.Embedding(t_max, d_model)

        # Mask token: learnable embedding for masked positions
        self.mask_token = nn.Parameter(torch.randn(d_model) * 0.02)

        # Input projection (features may come from different projectors)
        self.input_proj = nn.Linear(d_model, d_model)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers
        )

        # Output projection: predict target embeddings
        self.output_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            features: (B, 2, T_MAX, D) - token embeddings (video row 0, audio row 1)
            mask: (B, 2, T_MAX) bool - True = masked
            valid: (B, 2, T_MAX) bool - True = has real data

        Returns:
            predictions: (B, 2, T_MAX, D) - predicted embeddings (only masked positions matter)
        """
        B, M, T, D = features.shape
        device = features.device

        # Build position embeddings
        mod_ids = torch.arange(M, device=device).unsqueeze(1).expand(M, T)  # (M, T)
        time_ids = torch.arange(T, device=device).unsqueeze(0).expand(M, T)  # (M, T)
        pos_embed = self.modality_embed(mod_ids) + self.time_embed(time_ids)  # (M, T, D)
        pos_embed = pos_embed.unsqueeze(0).expand(B, -1, -1, -1)  # (B, M, T, D)

        # Replace masked positions with mask token
        tokens = self.input_proj(features) + pos_embed
        mask_expanded = mask.unsqueeze(-1).expand_as(tokens)  # (B, M, T, D)
        mask_token = self.mask_token.view(1, 1, 1, D).expand_as(tokens)
        tokens = torch.where(mask_expanded, mask_token + pos_embed, tokens)

        # Flatten grid to sequence: (B, M*T, D)
        tokens = tokens.view(B, M * T, D)

        # Attention mask: ignore positions that are neither valid nor masked
        # (we want the transformer to see valid-unmasked + masked positions,
        #  but not padding positions)
        attn_valid = (valid | mask).view(B, M * T)  # (B, M*T)
        # PyTorch TransformerEncoder uses src_key_padding_mask where True = IGNORE
        padding_mask = ~attn_valid  # True = padding (ignore)

        # Run transformer
        output = self.transformer(tokens, src_key_padding_mask=padding_mask)

        # Project to prediction space
        output = self.output_proj(output)

        # Reshape back to grid
        predictions = output.view(B, M, T, D)
        return predictions


class JEPAClassifier(nn.Module):
    """
    Emotion classifier that uses a pretrained JEPA predictor backbone.

    Freezes or fine-tunes the predictor, adds a classification head.
    """

    def __init__(
        self,
        predictor: JEPAPredictor,
        n_classes: int = 7,
        freeze_predictor: bool = True,
        pool: str = "mean",
    ):
        super().__init__()
        self.predictor = predictor
        self.pool = pool
        d = predictor.d_model

        if freeze_predictor:
            for param in predictor.parameters():
                param.requires_grad = False

        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(0.2),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d // 2, n_classes),
        )

    def forward(
        self,
        features: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            features: (B, 2, T_MAX, D)
            valid: (B, 2, T_MAX) bool

        Returns:
            logits: (B, n_classes)
        """
        B, M, T, D = features.shape
        device = features.device

        # No masking for classification - use all tokens
        no_mask = torch.zeros(B, M, T, dtype=torch.bool, device=device)

        # Get predictor representations
        # We use the transformer output (not predictions) as features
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

        # Pool over valid positions
        valid_expanded = valid.unsqueeze(-1).expand_as(output).float()
        if self.pool == "mean":
            pooled = (output * valid_expanded).sum(dim=(1, 2)) / valid_expanded.sum(dim=(1, 2)).clamp(min=1)
        else:
            raise ValueError(f"Unknown pool: {self.pool}")

        return self.head(pooled)


class JEPADataset(Dataset):
    """
    Dataset that loads pre-extracted .pt feature files.

    Returns RAW encoder features (video: 1024-d, audio: 768-d).
    Projection to common dim happens in the model, so gradients flow.

    Each .pt file contains:
        sample_id, label, length, has_video, has_audio,
        video_features (T_MAX, 1024), audio_features (T_MAX, 768)
    """

    VIDEO_DIM = 1024
    AUDIO_DIM = 768

    LABEL_TO_IDX = {
        "anger": 0, "disgust": 1, "fear": 2, "joy": 3,
        "neutral": 4, "sadness": 5, "surprise": 6,
    }

    def __init__(
        self,
        feature_dir: str | Path,
        masking: JEPAMasking | None = None,
    ):
        self.feature_dir = Path(feature_dir)
        self.masking = masking

        # Find all .pt files
        self.files = sorted(self.feature_dir.glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No .pt files in {feature_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = torch.load(self.files[idx], map_location="cpu", weights_only=False)

        has_video = data.get("has_video", False)
        has_audio = data.get("has_audio", False)
        length = data["length"]
        label = self.LABEL_TO_IDX[data["label"]]

        # Return raw features at native dims
        video_raw = torch.zeros(T_MAX, self.VIDEO_DIM)
        audio_raw = torch.zeros(T_MAX, self.AUDIO_DIM)
        valid = torch.zeros(N_MODALITIES, T_MAX, dtype=torch.bool)

        if has_video and "video_features" in data:
            vf = data["video_features"][:T_MAX]  # (T, 1024)
            video_raw[:vf.shape[0]] = vf
            valid[0, :length] = True

        if has_audio and "audio_features" in data:
            af = data["audio_features"][:T_MAX]  # (T, 768)
            audio_raw[:af.shape[0]] = af
            valid[1, :length] = True

        # Generate mask if masking is provided
        if self.masking is not None:
            mask = self.masking(has_video, has_audio, length)
        else:
            mask = torch.zeros(N_MODALITIES, T_MAX, dtype=torch.bool)

        return {
            "video_raw": video_raw,
            "audio_raw": audio_raw,
            "valid": valid,
            "mask": mask,
            "label": label,
            "length": length,
            "has_video": has_video,
            "has_audio": has_audio,
        }


class JEPAWithProjection(nn.Module):
    """
    Wraps JEPAPredictor with learnable projection layers.
    Projects raw video (1024-d) and audio (768-d) to common dim,
    then runs the predictor.
    """

    def __init__(
        self,
        predictor: JEPAPredictor,
        video_dim: int = 1024,
        audio_dim: int = 768,
        common_dim: int = COMMON_DIM,
    ):
        super().__init__()
        self.predictor = predictor
        self.video_proj = nn.Linear(video_dim, common_dim)
        self.audio_proj = nn.Linear(audio_dim, common_dim)
        nn.init.xavier_uniform_(self.video_proj.weight)
        nn.init.xavier_uniform_(self.audio_proj.weight)

    def project(self, video_raw, audio_raw):
        """Project raw features to common dim. Returns (B, 2, T, D)."""
        video_proj = self.video_proj(video_raw)  # (B, T, D)
        audio_proj = self.audio_proj(audio_raw)  # (B, T, D)
        return torch.stack([video_proj, audio_proj], dim=1)  # (B, 2, T, D)

    def forward(self, video_raw, audio_raw, mask, valid):
        features = self.project(video_raw, audio_raw)
        predictions = self.predictor(features, mask, valid)
        return predictions, features
