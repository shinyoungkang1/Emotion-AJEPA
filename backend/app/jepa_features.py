"""
Feature extraction using frozen V-JEPA 2 (video) and Wav2Vec2 (audio) encoders.

Extracts per-timestep embeddings from video frames and audio chunks,
projects both to a common dimension, and saves as .pt files.
"""
from __future__ import annotations

import math
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn as nn
import torchaudio
import torchvision.transforms as T

COMMON_DIM = 512
TARGET_FPS = 2
T_MAX = 12  # max timesteps (covers up to 6 seconds at 2fps)
AUDIO_SAMPLE_RATE = 16000
VIDEO_RESOLUTION = 256

# ImageNet normalization (used by V-JEPA 2)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_video_encoder(device: torch.device) -> nn.Module:
    """Load frozen V-JEPA 2 ViT-L encoder from HuggingFace."""
    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        "facebook/vjepa2-vitl-fpc64-256",
        trust_remote_code=True,
    )
    model = model.to(device).eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def load_video_processor():
    """Load V-JEPA 2 video processor."""
    from transformers import AutoVideoProcessor

    return AutoVideoProcessor.from_pretrained(
        "facebook/vjepa2-vitl-fpc64-256",
        trust_remote_code=True,
    )


def load_audio_encoder(device: torch.device) -> nn.Module:
    """Load frozen Wav2Vec2-Base encoder from HuggingFace."""
    from transformers import Wav2Vec2Model

    model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
    model = model.to(device).eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


class FeatureProjector(nn.Module):
    """Projects video and audio features to a common dimension."""

    def __init__(self, video_dim: int = 1024, audio_dim: int = 768, common_dim: int = COMMON_DIM):
        super().__init__()
        self.proj_video = nn.Linear(video_dim, common_dim)
        self.proj_audio = nn.Linear(audio_dim, common_dim)

    def project_video(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_video(x)

    def project_audio(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_audio(x)


def extract_frames(video_path: str, target_fps: int = TARGET_FPS, t_max: int = T_MAX) -> torch.Tensor | None:
    """
    Extract frames from a video file at target_fps using PyAV.

    Returns: Tensor of shape (T, C, H, W) with T <= t_max, or None on failure.
    """
    try:
        container = av.open(video_path)
        stream = container.streams.video[0]
        original_fps = float(stream.average_rate) if stream.average_rate else 30.0
    except Exception:
        return None

    if original_fps <= 0:
        original_fps = 30.0

    step = max(1, round(original_fps / target_fps))

    raw_frames = []
    try:
        for i, frame in enumerate(container.decode(video=0)):
            if i % step == 0:
                img = frame.to_ndarray(format="rgb24")  # (H, W, 3) uint8
                raw_frames.append(img)
            if len(raw_frames) >= t_max:
                break
    except Exception:
        pass
    finally:
        container.close()

    if not raw_frames:
        return None

    # Convert to tensor: (T, C, H, W) float32
    frames = torch.from_numpy(np.stack(raw_frames)).permute(0, 3, 1, 2).float() / 255.0

    # Resize and normalize for V-JEPA 2
    transform = T.Compose([
        T.Resize((VIDEO_RESOLUTION, VIDEO_RESOLUTION), antialias=True),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    frames = torch.stack([transform(f) for f in frames])

    return frames


def _load_audio_pyav(path: str, target_sr: int = AUDIO_SAMPLE_RATE) -> tuple[torch.Tensor, int] | None:
    """Load audio from any file using PyAV. Returns (waveform, sample_rate) or None."""
    try:
        container = av.open(path)
        if not container.streams.audio:
            container.close()
            return None
        stream = container.streams.audio[0]
        sr = stream.sample_rate

        frames = []
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray()  # (channels, samples)
            frames.append(arr)
        container.close()

        if not frames:
            return None

        audio = np.concatenate(frames, axis=1)  # (channels, total_samples)
        waveform = torch.from_numpy(audio).float()

        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample if needed
        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
            waveform = resampler(waveform)

        return waveform, target_sr
    except Exception:
        return None


def extract_audio_chunks(
    video_path: str,
    n_timesteps: int,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> torch.Tensor | None:
    """
    Extract audio from a video/audio file, chunk into n_timesteps segments.

    Returns: Tensor of shape (T, samples_per_chunk) or None on failure.
    """
    result = _load_audio_pyav(video_path, sample_rate)
    if result is None:
        return None
    waveform, sr = result

    if waveform.shape[1] == 0:
        return None

    waveform = waveform.squeeze(0)  # (total_samples,)
    total_samples = waveform.shape[0]
    samples_per_chunk = total_samples // n_timesteps

    if samples_per_chunk < 400:  # too short
        return None

    chunks = []
    for i in range(n_timesteps):
        start = i * samples_per_chunk
        end = start + samples_per_chunk
        chunks.append(waveform[start:end])

    return torch.stack(chunks)  # (T, samples_per_chunk)


TUBELET_SIZE = 2
SPATIAL_PATCHES = (VIDEO_RESOLUTION // 16) ** 2  # 256 for 256x256 images


@torch.no_grad()
def encode_frames_vjepa2(
    frames: torch.Tensor,
    encoder: nn.Module,
    device: torch.device,
) -> torch.Tensor:
    """
    Encode video frames through V-JEPA 2.

    V-JEPA 2 expects pixel_values_videos of shape (B, T, C, H, W).
    Tubelet size is 2, so T must be even (>= 2). Patches are ordered as
    (n_temporal_patches, n_spatial_patches) where:
      n_temporal_patches = T // tubelet_size
      n_spatial_patches = (H/16) * (W/16) = 256

    Args:
        frames: (T, C, H, W) tensor of preprocessed frames
        encoder: V-JEPA 2 model
        device: torch device

    Returns: (T, 1024) tensor of per-frame embeddings
    """
    n_frames = frames.shape[0]

    # V-JEPA 2 needs even number of frames (tubelet_size=2)
    if n_frames < 2:
        # Duplicate the single frame
        frames = frames.repeat(2, 1, 1, 1)
    elif n_frames % 2 != 0:
        # Pad with last frame
        frames = torch.cat([frames, frames[-1:]], dim=0)

    padded_t = frames.shape[0]
    n_temporal_patches = padded_t // TUBELET_SIZE

    # V-JEPA 2 expects (B, T, C, H, W)
    video_tensor = frames.unsqueeze(0).to(device)  # (1, T, C, H, W)

    outputs = encoder(pixel_values_videos=video_tensor)
    last_hidden = outputs.last_hidden_state  # (1, N_patches, 1024)

    # Patches are ordered: n_temporal_patches * n_spatial_patches
    # Reshape to (n_temporal, n_spatial, D) and mean-pool spatial
    hidden = last_hidden[0]  # (N_patches, 1024)
    hidden = hidden.view(n_temporal_patches, SPATIAL_PATCHES, -1)  # (n_t, 256, 1024)
    temporal_embeddings = hidden.mean(dim=1)  # (n_t, 1024)

    # Map temporal patches back to original frames
    # Each temporal patch covers TUBELET_SIZE frames
    frame_embeddings = []
    for i in range(n_frames):
        t_idx = min(i // TUBELET_SIZE, n_temporal_patches - 1)
        frame_embeddings.append(temporal_embeddings[t_idx])

    return torch.stack(frame_embeddings).cpu()  # (T, 1024)


@torch.no_grad()
def encode_audio_chunks(
    chunks: torch.Tensor,
    encoder: nn.Module,
    device: torch.device,
) -> torch.Tensor:
    """
    Encode audio chunks through Wav2Vec2.

    Args:
        chunks: (T, samples_per_chunk) tensor
        encoder: Wav2Vec2 model

    Returns: (T, 768) tensor of per-chunk embeddings
    """
    embeddings = []
    for chunk in chunks:
        # Wav2Vec2 expects (batch, samples)
        inputs = chunk.unsqueeze(0).to(device)
        outputs = encoder(inputs)
        # Mean pool over time dimension
        emb = outputs.last_hidden_state.mean(dim=1).squeeze(0)  # (768,)
        embeddings.append(emb.cpu())
    return torch.stack(embeddings)  # (T, 768)


def extract_and_save(
    sample_id: str,
    video_path: str | None,
    audio_path: str | None,
    label: str,
    video_encoder: nn.Module | None,
    video_processor,
    audio_encoder: nn.Module | None,
    device: torch.device,
    output_dir: Path,
) -> bool:
    """
    Extract features for one sample and save to disk.

    Returns True on success, False on failure.
    """
    video_features = None
    audio_features = None
    n_timesteps = None

    # Extract video frames
    if video_path and video_encoder is not None:
        frames = extract_frames(video_path)
        if frames is not None and frames.shape[0] > 0:
            n_timesteps = frames.shape[0]
            try:
                video_features = encode_frames_vjepa2(
                    frames, video_encoder, device
                )
            except Exception:
                video_features = None

    # Extract audio
    source_audio = audio_path or video_path
    if source_audio and audio_encoder is not None:
        if n_timesteps is None:
            # Audio-only: determine timesteps from duration using PyAV
            try:
                container = av.open(source_audio)
                stream = container.streams.audio[0]
                duration = float(stream.duration * stream.time_base)
                container.close()
                n_timesteps = min(T_MAX, max(1, round(duration * TARGET_FPS)))
            except Exception:
                n_timesteps = 4  # fallback

        chunks = extract_audio_chunks(source_audio, n_timesteps)
        if chunks is not None:
            try:
                audio_features = encode_audio_chunks(chunks, audio_encoder, device)
            except Exception:
                audio_features = None

    # Need at least one modality
    if video_features is None and audio_features is None:
        return False

    # Determine actual length
    if video_features is not None and audio_features is not None:
        length = min(video_features.shape[0], audio_features.shape[0])
        video_features = video_features[:length]
        audio_features = audio_features[:length]
    elif video_features is not None:
        length = video_features.shape[0]
    else:
        length = audio_features.shape[0]

    # Pad to T_MAX
    def pad_to_tmax(tensor, dim):
        if tensor.shape[0] >= T_MAX:
            return tensor[:T_MAX]
        padding = torch.zeros(T_MAX - tensor.shape[0], dim)
        return torch.cat([tensor, padding], dim=0)

    result = {
        "sample_id": sample_id,
        "label": label,
        "length": length,
        "has_video": video_features is not None,
        "has_audio": audio_features is not None,
    }

    if video_features is not None:
        result["video_features"] = pad_to_tmax(video_features, video_features.shape[1])
    if audio_features is not None:
        result["audio_features"] = pad_to_tmax(audio_features, audio_features.shape[1])

    # Save
    safe_name = sample_id.replace(":", "_").replace("/", "_")
    output_path = output_dir / f"{safe_name}.pt"
    torch.save(result, output_path)
    return True
