# Experiment Plan

## Benchmark Goal

Measure whether multimodal embeddings place emotionally similar samples near each other across image, audio, video, and text.

## Recommended Experiment Order

1. `same-vs-different-emotion`
   Use RAVDESS to check whether same-emotion pairs are closer than different-emotion pairs.
2. `text-to-media-retrieval`
   Use emotion prompts like `joy`, `fear`, and `sadness` to retrieve matching samples.
3. `linear-probe-emotion-classification`
   Train a small classifier on fixed embeddings and measure separability.
4. `cross-dataset-generalization`
   Train on one dataset and test on another to measure robustness.
5. `valence-arousal-regression`
   Add dimensional evaluation once AffectNet or IEMOCAP is available.
6. `human-spotcheck-review`
   Use the frontend to inspect failure cases, cluster drift, and label ambiguity.

## Metrics

- cosine margin: average same-label similarity minus different-label similarity
- Recall@k: text-to-media or media-to-media retrieval quality
- macro F1: balanced emotion classification quality
- confusion matrix: where labels collapse into each other
- Pearson r: valence/arousal regression strength
- cluster purity / NMI: unsupervised structure quality

## Success Criteria

- same-emotion similarity is consistently above different-emotion similarity
- text emotion prompts retrieve matching audio, video, and image examples better than random
- a linear probe beats a label-frequency baseline by a clear margin
- cross-dataset performance degrades gracefully instead of collapsing
- common failures are interpretable in the UI and ontology

## Dataset Fit

| Experiment | Primary Datasets | Why |
| --- | --- | --- |
| same-vs-different-emotion | RAVDESS | clean labels, short clips, easy debugging |
| text-to-media-retrieval | RAVDESS, MELD, FER+ | direct emotion label prompts vs media |
| linear-probe-emotion-classification | RAVDESS, FER+ | stable starter baselines |
| cross-dataset-generalization | RAVDESS -> MELD, FER+ -> AffectNet | checks transfer, not just memorization |
| valence-arousal-regression | AffectNet, IEMOCAP | dimensional labels |
| human-spotcheck-review | all | inspect edge cases and ontology gaps |

## Output Artifacts

- `data/curated/*.jsonl`
  Unified sample manifests after ingestion.
- `artifacts/embeddings/*.jsonl`
  Embedding outputs keyed by sample id, model, and modality.
- `artifacts/evaluations/*.json`
  Metrics, confusion matrices, and retrieval summaries.
- `artifacts/reports/*.md`
  Human-readable run summaries.
