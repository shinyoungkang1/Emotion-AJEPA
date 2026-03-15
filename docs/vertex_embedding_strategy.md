# Vertex Embedding Strategy

## Goal

Run a cheap smoke test before any large embedding job, then schedule the real run in client-side batches.

## Current Vertex Reality

For the current official Gemini embedding model page on Vertex AI:

- model: `gemini-embedding-2-preview`
- supported modalities: `text`, `image`, `audio`, `video`, `pdf`
- output dimension: `3072`
- text limit: up to `8192` tokens
- audio limit: up to `80` seconds
- video limit with audio: up to `80` seconds
- video limit without audio: up to `120` seconds
- batch prediction: not supported

That means:

- `MELD` video clips are mostly eligible for Gemini video embeddings
- `RAVDESS` audio-only clips are eligible for Gemini audio embeddings
- we should keep the output dimension fixed at `3072`

## Cost And Speed Rules

- always run a smoke test first
- keep smoke test small, for example `2` items per label per modality
- do not pass transcript text as contextual text when benchmarking pure video embeddings
- use client-side batches for throughput
- client-side batching helps speed, not price
- record total eligible video seconds before a large run
- remember that Vertex batch prediction is not available for this model

## Suggested Workflow

1. Run preflight:

```bash
python scripts/plan_vertex_embeddings.py
```

2. Inspect:

- `artifacts/evaluations/vertex_preflight.json`
- `artifacts/reports/vertex_preflight.md`

3. Execute only the smoke set first.

4. Review outputs and only then launch the larger run.

## Why This Matters

- it catches modality support mismatches early
- it prevents us from paying to process over-limit samples
- it helps us choose reasonable client batch sizes
- it keeps the benchmark honest by separating pure text, pure audio, and pure video runs
