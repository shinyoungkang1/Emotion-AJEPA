# Emotion-AJEPA

**Audio Joint-Embedding Predictive Architecture for Emotion Recognition**

A self-supervised audio encoder trained from scratch using JEPA objectives on mel spectrograms, then evaluated on emotion classification. Unlike approaches that rely on frozen pretrained encoders (Wav2Vec2, HuBERT), A-JEPA learns audio representations directly — enabling emotion-specific feature learning.

## Architecture

```
Raw Audio ──→ Mel Spectrogram (128×512) ──→ 16×16 Patches (8×32 = 256 tokens)
                                                    │
                     ┌──────────────────────────────┤
                     │                              │
              [Multi-block Mask ~75%]               │
                     │                              │
              Visible Patches              All Patches
                     │                              │
              ViT-Small Encoder            Target Encoder (EMA)
              (384d, 12 layers)            (momentum copy)
                     │                              │
                 Predictor                    Target Reps
              (384d, 6 layers)                      │
                     │                              │
              Predicted Reps ──── MSE Loss ─── Masked Targets
```

### Key Components

| Component | Architecture | Params |
|-----------|-------------|--------|
| Encoder | ViT-Small (embed=384, depth=12, heads=6) | 21.5M |
| Predictor | Transformer (384d, 6 layers, 6 heads) | 10.9M |
| Target Encoder | EMA of encoder (τ: 0.996 → 1.0) | 21.5M (no grad) |
| Classifier Head | LayerNorm → Linear → GELU → Linear | 76K |

### Audio Pipeline

- **Input**: Raw audio → 16kHz mono
- **Spectrogram**: 128 mel bins, 1024 FFT, 160 hop (10ms frames)
- **Fixed size**: Pad/crop to 512 frames (5.12 seconds)
- **Patches**: 16×16 → 8 freq × 32 time = 256 patches
- **Masking**: Multi-block contiguous regions, ~75% masked

## Results

### RAVDESS (7-class emotion, audio-only)

| Method | Accuracy | Macro-F1 | Notes |
|--------|----------|----------|-------|
| A-JEPA frozen (linear probe) | 27.2% | 0.228 | Encoder frozen, head only |
| **A-JEPA fine-tuned** | **57.2%** | **0.569** | Full fine-tuning |
| A-JEPA from scratch | — | — | Baseline (in progress) |

#### Per-Class Performance (A-JEPA Fine-tuned)

| Emotion | Precision | Recall | F1 |
|---------|-----------|--------|-----|
| Anger | 0.602 | 0.614 | 0.608 |
| Disgust | 0.479 | 0.542 | 0.509 |
| Fear | 0.557 | 0.556 | 0.557 |
| Joy | 0.637 | 0.564 | 0.598 |
| Neutral | 0.591 | 0.729 | 0.652 |
| Sadness | 0.594 | 0.505 | 0.546 |
| Surprise | 0.488 | 0.547 | 0.516 |

### Context

This encoder was pretrained on only **~16K audio clips (~20 hours)** for **13 epochs**. For comparison:
- emotion2vec achieves 84.9% on RAVDESS using 10,000+ hours of pretraining data
- Wav2Vec2 (frozen) + classifier achieves 67.1% with 960 hours of pretraining

Scaling pretraining data (e.g., LibriSpeech 960h) should significantly improve results.

## Datasets

| Dataset | Samples | Modalities | Emotions |
|---------|---------|------------|----------|
| [RAVDESS](https://zenodo.org/record/1188976) | 2,452 | Audio (speech + song) | 7 classes |
| [MELD](https://affective-meld.github.io/) | 13,708 | Audio + Video | 7 classes |

## Project Structure

```
├── backend/app/
│   ├── ajepa_model.py          # Core A-JEPA: encoder, predictor, EMA, masking, datasets
│   ├── jepa_model.py           # Multimodal JEPA (V-JEPA 2 + Wav2Vec2 features)
│   ├── jepa_features.py        # Feature extraction with frozen encoders
│   ├── label_mapping.py        # Emotion label normalization
│   ├── ingest_ravdess.py       # RAVDESS data ingestion
│   ├── ingest_meld.py          # MELD data ingestion
│   └── ...
├── scripts/
│   ├── train_ajepa_pretrain.py # A-JEPA self-supervised pretraining
│   ├── train_ajepa_classify.py # A-JEPA emotion classification evaluation
│   ├── extract_ajepa_mels.py   # Pre-extract mel spectrograms (caching)
│   ├── train_jepa_pretrain.py  # Multimodal JEPA pretraining
│   ├── train_jepa_classify.py  # Multimodal JEPA classification (v1)
│   ├── train_jepa_classify_v2.py # With class-weighted loss + per-dataset eval
│   └── ...
├── data/
│   ├── raw/                    # Downloaded datasets (not in git)
│   └── curated/                # Normalized manifests (JSONL)
├── artifacts/                  # Model checkpoints & features (not in git)
├── docs/                       # Documentation
├── tests/                      # Test suite
└── ontology/                   # Emotion ontology schema
```

## Quick Start

### Setup

```bash
# Clone
git clone https://github.com/shinyoungkang1/Emotion-AJEPA.git
cd Emotion-AJEPA

# Environment
python -m venv .venv
source .venv/bin/activate
pip install torch torchaudio torchvision
pip install numpy scikit-learn av

# Download datasets
python scripts/download_datasets.py --dataset ravdess --format shell
# Follow printed instructions to download RAVDESS

# Ingest
python scripts/ingest_datasets.py --dataset ravdess \
  --input data/raw/ravdess --output data/curated/ravdess.jsonl
```

### Pre-extract Mel Spectrograms

```bash
python scripts/extract_ajepa_mels.py
# Saves cached .pt files to artifacts/ajepa_mels/ (~4GB)
```

### Pretrain A-JEPA

```bash
python scripts/train_ajepa_pretrain.py \
  --epochs 100 \
  --batch-size 64 \
  --lr 1.5e-4
# Saves best_model.pt to artifacts/ajepa_pretrain/
```

### Evaluate on Emotion Classification

```bash
python scripts/train_ajepa_classify.py \
  --pretrained artifacts/ajepa_pretrain/best_model.pt \
  --epochs 30 \
  --batch-size 64
# 5-fold stratified CV, reports accuracy + macro-F1
```

## Requirements

- Python 3.10+
- PyTorch 2.0+
- torchaudio
- scikit-learn
- av (PyAV)
- numpy

## Previous Experiments (Multimodal JEPA)

Before A-JEPA, we explored a multimodal JEPA approach using frozen V-JEPA 2 (video) + Wav2Vec2 (audio) encoders with a learnable predictor transformer. Key finding: frozen encoder features don't contain emotion-specific information, so pretraining the predictor barely helped (49.0% vs 48.8%). This motivated building A-JEPA to train the encoder itself.

| Config | RAVDESS Acc | Combined Acc | Macro-F1 |
|--------|------------|-------------|----------|
| Frozen Wav2Vec2 + Classifier | 67.1% | 46.8% | 0.356 |
| Pretrained JEPA (fine-tuned) | — | 49.0% | — |
| From scratch | — | 48.8% | — |

## Roadmap

- [ ] Download LibriSpeech train-clean-100 (100h, 6.3GB) for pretraining
- [ ] Retrain A-JEPA with more data on cloud GPU/TPU
- [ ] Complete classification experiments (scratch baseline, combined dataset)
- [ ] Compare against emotion2vec, HuBERT, WavLM baselines
- [ ] Add CREMA-D dataset for cross-corpus evaluation
- [ ] Scale to ViT-Base encoder with larger pretraining corpus

## License

Research use. Datasets have their own licenses:
- RAVDESS: CC BY-NC-SA 4.0
- MELD: See project distribution terms

## Acknowledgments

- [V-JEPA 2](https://github.com/facebookresearch/jepa) — Meta's video JEPA architecture
- [I-JEPA](https://github.com/facebookresearch/ijepa) — Image JEPA that inspired this work
- [emotion2vec](https://github.com/ddlBoJack/emotion2vec) — Emotion-specific audio pretraining
