# Finish Plan

## Current State

What we already have:

- dataset registry with source URLs and access modes
- experiment catalog with initial benchmark definitions
- backend and frontend structure sketches
- ontology draft for emotions, dimensions, and evaluation objects
- tests that keep the scaffold internally consistent

What we do not have yet:

- any downloaded datasets in `data/raw/`
- any normalized manifests in `data/curated/`
- any embedding runs
- any evaluation outputs
- any running backend or frontend app

## Answer To "Do We Have The Data?"

No. As of March 11, 2026, this repo has the plan and download instructions, but no local dataset files yet.

That means:

- we do not yet have raw audio, video, or image files in the workspace
- we do not yet have parsed labels stored in a local manifest
- we do not yet have label-to-ontology mappings persisted anywhere except the ontology draft and planning docs

## Do The Datasets Already Have Labels?

Yes, the planned benchmark datasets already come with labels or annotations. We do not need to invent the ground truth labels ourselves.

### Phase 1 Datasets

`ravdess`

- labels are built into the file naming convention
- categories include: `neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`
- we can parse labels directly from filenames during ingestion
- audio and video are aligned by design

`meld`

- labels come from the released metadata tables
- labels include conversation-level emotion classes and sentiment
- transcripts are included, so text is already aligned to each utterance
- audio/video clips are linked to those metadata rows

### Phase 2 Datasets

`iemocap`

- labels come from official annotations
- supports categorical emotions and dimensional annotations
- access is gated, but once downloaded the labels are part of the release

`affectnet`

- labels come from official image annotations
- supports categorical expressions and valence/arousal style signals
- access is gated

`ferplus`

- labels come from annotation distributions
- images come from FER2013, annotations from FER+
- useful for still-image emotion experiments

## Canonical Label Mapping

We should not evaluate directly on each dataset's raw label vocabulary. We now have a concrete mapping policy in [docs/label_mapping.md](/home/shin/emotion/docs/label_mapping.md) and [backend/app/label_mapping.py](/home/shin/emotion/backend/app/label_mapping.py).

### Canonical Benchmark Set

- `anger`
- `disgust`
- `fear`
- `joy`
- `neutral`
- `sadness`
- `surprise`

### Auxiliary Preserved Labels

- `calm`
- `contempt`
- `excited`
- `frustrated`
- `non-face`
- `other`
- `unknown`

### Evaluation Rule

- keep `source_label` for every sample
- map into `canonical_label_core7` when possible
- preserve `auxiliary_label` when a source label does not cleanly belong in the shared benchmark
- run cross-dataset metrics only on samples with a non-null `canonical_label_core7`

## Unified Sample Manifest We Need To Create

Each normalized sample in `data/curated/` should contain:

- `sample_id`
- `dataset_id`
- `split`
- `source_label`
- `canonical_label_core7`
- `auxiliary_label` if needed
- `valence` if available
- `arousal` if available
- `text` if available
- `modality_paths.image`
- `modality_paths.audio`
- `modality_paths.video`
- `speaker_id` if available
- `utterance_id` or source item id
- `license` and provenance fields

This manifest becomes the contract for all embeddings and evaluations.

## Exact Plan For Testing Emotion

We are not trying to ask the model "what emotion is this?" in free-form first. The stronger benchmark is to test whether the embedding space preserves emotional structure.

### Test 1: Same Emotion vs Different Emotion

Question:

- are samples with the same label closer together than samples with different labels?

How:

- embed each sample
- compute cosine similarity for same-label pairs and different-label pairs
- measure the margin between the two groups

Why:

- this is the fastest sanity check
- it avoids overfitting a classifier too early

Success:

- same-label pairs should have a clearly higher average similarity than different-label pairs

### Test 2: Text To Media Retrieval

Question:

- if we embed the text query `joy` or `sadness`, do we retrieve matching audio/video/image samples?

How:

- embed canonical emotion prompts
- retrieve nearest media samples by cosine similarity
- compute Recall@1, Recall@5, and MRR

Why:

- this directly tests cross-modal emotional alignment
- it is especially important if we want one embedding space for text, audio, video, and image

Success:

- retrieved top-k samples should be enriched for the matching label

### Test 3: Linear Probe Classification

Question:

- can a simple classifier recover emotion labels from frozen embeddings?

How:

- generate embeddings once
- train logistic regression or linear SVM on the embeddings
- evaluate on held-out data

Why:

- strong embeddings should make emotion linearly separable
- a simple probe is easier to interpret than a full model

Success:

- macro F1 should beat a majority-class baseline by a comfortable margin

### Test 4: Cross-Modal Matching

Question:

- does an audio clip for `anger` land near the matching video frame or text transcript for `anger`?

How:

- construct aligned items from RAVDESS and MELD
- compare nearest-neighbor retrieval across modalities
- evaluate audio->text, text->audio, video->text, image->text

Why:

- this is the main multimodal promise of the embedding approach

Success:

- matching cross-modal items rank above non-matching ones more often than chance

### Test 5: Cross-Dataset Generalization

Question:

- do embeddings preserve emotion similarly on both clean acted data and noisier conversational data?

How:

- fit the linear probe on one dataset
- test on a different dataset with mapped labels

Why:

- this tells us whether the embedding is learning emotion or memorizing dataset quirks

Success:

- the performance should drop somewhat, but not collapse

### Test 6: Dimensional Emotion

Question:

- do embeddings preserve valence and arousal as continuous structure?

How:

- use datasets with dimensional labels
- fit linear regression or kNN regression on embeddings
- measure Pearson r and MAE

Why:

- this catches cases where the model understands affect gradients better than discrete categories

Success:

- valence and arousal should be predictable above weak baselines

## Concrete Remaining Work

### Phase 0: Data Acquisition

1. Download `ravdess` starter assets into `data/raw/ravdess/`.
2. Download `meld` raw archive into `data/raw/meld/`.
3. Record checksums and download dates.
4. Extract nested archives with `python scripts/extract_archives.py --input data/raw`.

Deliverable:

- raw files present locally

### Phase 1: Ingestion

1. Build `backend/app/ingest_ravdess.py`.
2. Build `backend/app/ingest_meld.py`.
3. Parse raw labels into the canonical label set.
4. Emit `data/curated/ravdess.jsonl` and `data/curated/meld.jsonl`.

Deliverable:

- unified manifests with resolved labels and paths

Example commands:

```bash
python scripts/ingest_datasets.py --dataset ravdess --input data/raw/ravdess --output data/curated/ravdess.jsonl
python scripts/ingest_datasets.py --dataset meld --input data/raw/meld --output data/curated/meld.jsonl
```

### Phase 2: Image Extraction

1. Extract representative frames from video samples.
2. Store frame metadata in the sample manifest.
3. Decide whether to use:
   - one middle frame
   - k evenly spaced frames
   - face-cropped frames

Recommended first pass:

- one middle frame plus one peak-expression frame if detectable

Deliverable:

- image paths added to the manifest

### Phase 3: Embedding Runner

1. Build a batch embedding job runner.
2. Support text, image, audio, and video inputs.
3. Persist embeddings to `artifacts/embeddings/`.
4. Keep run metadata:
   - model name
   - date
   - input modality
   - source file
   - preprocessing settings

Deliverable:

- reproducible embedding artifacts

### Phase 4: Evaluation Runner

1. Implement similarity metrics.
2. Implement retrieval metrics.
3. Implement linear probes.
4. Implement cross-dataset evaluation.
5. Emit JSON metrics and markdown summaries.

Deliverable:

- reproducible evaluation outputs in `artifacts/evaluations/` and `artifacts/reports/`

### Phase 5: Review UI

1. Build dataset explorer.
2. Build sample inspector.
3. Build embedding map.
4. Build ontology graph viewer.
5. Build evaluation dashboard.

Deliverable:

- UI for debugging and human review

### Phase 6: Phase-Two Datasets

1. Request access to `iemocap`.
2. Request access to `affectnet`.
3. Optionally pull `ferplus`.
4. Extend the ingestion and label mapping logic.

Deliverable:

- stronger generalization and dimensional benchmarks

## Definition Of Done

We can say the experiment is complete when all of the following are true:

- at least one public audio/video dataset is downloaded and normalized
- at least one image benchmark path exists, either extracted frames or a dedicated image dataset
- embeddings are generated for every planned modality
- same-vs-different similarity results are computed
- text-to-media retrieval results are computed
- linear probe results are computed
- cross-modal and cross-dataset results are computed where data permits
- ontology mappings are reflected in the manifests and UI
- a final report explains where the embeddings succeed and fail on emotion

## Recommended Immediate Next Step

The fastest path to first real evidence is:

1. download `ravdess`
2. download `meld`
3. build ingestion for both
4. create the canonical manifest
5. run same-vs-different similarity
6. run text-to-media retrieval

That gives us the first honest answer on whether the embeddings capture emotion before we invest in the full app.
