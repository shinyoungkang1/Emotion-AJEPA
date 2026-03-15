# Dataset Plan

## Model Notes

- As of March 11, 2026, the official Gemini Embeddings docs list `gemini-embedding-2-preview` with input support for text, image, video, audio, and PDF.
- Google Cloud Vertex AI also offers `multimodalembedding@001` for image, text, and video, but its docs say audio is not used when generating video embeddings.
- For an emotion benchmark, that means:
  - use `gemini-embedding-2-preview` when you want a single embedding entry point for audio, video, image, and text
  - use `multimodalembedding@001` only as a fallback for image/video/text comparisons

## Recommended Acquisition Order

1. `ravdess`
   Fastest clean starter set for audio and video emotion labels.
2. `meld`
   Adds conversational audio, video, and text in the wild.
3. `ravdess` or `meld` frame extraction
   Gives us an image benchmark without waiting on another license flow.
4. `iemocap`
   Stronger multimodal benchmark once access is approved.
5. `affectnet`
   Best still-image benchmark once access is approved.
6. `ferplus`
   Useful image fallback, but it depends on the original FER2013 data from Kaggle.

## Dataset Table

| Dataset | Best For | Native Modalities | Access | Local Folder |
| --- | --- | --- | --- | --- |
| RAVDESS | clean acted emotion benchmark | audio, video | public | `data/raw/ravdess/` |
| MELD | conversational multimodal emotion | audio, video, text | public | `data/raw/meld/` |
| IEMOCAP | rich multimodal research benchmark | audio, video, text | gated request | `data/raw/iemocap/` |
| AffectNet | large-scale still-image emotion | image | gated request | `data/raw/affectnet/` |
| FER+ | lightweight image fallback | image | manual + Kaggle auth | `data/raw/ferplus/` |

## How To Pull Data Here

Generate commands:

```bash
python scripts/download_datasets.py --dataset ravdess --dataset meld --format shell
python scripts/download_datasets.py --dataset ravdess --format json
python scripts/download_datasets.py --dataset all --format markdown
```

Example public download commands:

```bash
mkdir -p data/raw/ravdess
curl -L "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1" -o data/raw/ravdess/Audio_Speech_Actors_01-24.zip
curl -L "https://zenodo.org/records/1188976/files/Audio_Song_Actors_01-24.zip?download=1" -o data/raw/ravdess/Audio_Song_Actors_01-24.zip
mkdir -p data/raw/meld
curl -L "https://web.eecs.umich.edu/~mihalcea/downloads/MELD.Raw.tar.gz" -o data/raw/meld/MELD.Raw.tar.gz
```

If we want the entire RAVDESS archive in one shot:

```bash
mkdir -p data/raw/ravdess
curl -L "https://zenodo.org/api/records/1188976/files-archive" -o data/raw/ravdess/ravdess_full_archive.zip
```

## Practical Notes

- Start with RAVDESS audio-only and MELD raw.
- Extract still frames from video before investing in another image dataset.
- Treat IEMOCAP and AffectNet as phase-two datasets because both require manual approval steps.
- FER+ is still useful, but the labels are public while the original FER2013 images come from Kaggle, so it is not frictionless for automation.

## Official Sources

- Gemini Embeddings: [Google AI for Developers](https://ai.google.dev/gemini-api/docs/embeddings)
- Vertex multimodal embeddings: [Google Cloud Vertex AI](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/embeddings/get-multimodal-embeddings)
- RAVDESS: [Zenodo record](https://zenodo.org/records/1188976)
- MELD: [Project site](https://affective-meld.github.io/)
- IEMOCAP: [USC SAIL release page](https://sail.usc.edu/iemocap/iemocap_release.htm)
- AffectNet: [Dataset page](https://www.mohammadmahoor.com/pages/databases/affectnet/)
- AffectNet request form: [Request form](https://mohammadmahoor.com/pages/databases/affectnet/forms/affectnet/)
- FER+ annotations: [Microsoft FERPlus repository](https://github.com/microsoft/FERPlus)
