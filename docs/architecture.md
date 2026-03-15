# Architecture

## Repo Shape

```text
backend/
  app/
    domain.py
    registry.py
    api_contract.py
    ontology.py
frontend/
  src/
    app/
      routes.ts
    lib/
      api.ts
    types/
      domain.ts
experiments/
  catalog.py
ontology/
  emotion_ontology.json
scripts/
  download_datasets.py
tests/
  test_registry.py
  test_experiments.py
  test_api_contract.py
  test_ontology.py
data/
  raw/
  curated/
artifacts/
  embeddings/
  evaluations/
  reports/
```

## Backend Responsibilities

- dataset registry
  Canonical source of truth for where data comes from and how it should land locally.
- ingestion planning
  Turn dataset ids into download commands and manual access steps.
- ontology serving
  Expose the emotion graph to the frontend and evaluations.
- experiment orchestration
  Register experiment specs, validation rules, and output paths.
- API surface
  Keep a stable contract for datasets, samples, embedding jobs, evaluations, and ontology views.

## Frontend Responsibilities

- Dataset Explorer
  Show what we have downloaded, what is pending, and access blockers.
- Sample Inspector
  Preview media, labels, annotations, and embedding metadata.
- Embedding Map
  Plot clusters and nearest neighbors by modality.
- Evaluation Runs
  Show retrieval, clustering, and classification metrics.
- Ontology Graph
  Visualize emotion concepts, dimensions, and dataset label mappings.

## Data Flow

1. Download raw archives into `data/raw/<dataset>/`.
2. Normalize them into a sample manifest in `data/curated/`.
3. Run embedding jobs against the chosen model.
4. Persist metrics and artifacts under `artifacts/`.
5. Inspect results in the frontend and use the ontology to explain error patterns.

## Why This Split

- Python is the best fit for ingestion and evaluation work.
- TypeScript is the best fit for a fast exploratory UI.
- The ontology sits between them so labels, dimensions, and mappings stay consistent.
