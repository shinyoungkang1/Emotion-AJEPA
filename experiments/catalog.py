from __future__ import annotations

from backend.app.domain import ExperimentSpec
from backend.app.registry import get_dataset


EXPERIMENT_SPECS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        id="same-vs-different-emotion",
        name="Same vs Different Emotion Similarity",
        question="Are same-emotion samples closer than different-emotion samples?",
        datasets=("ravdess",),
        modalities=("audio", "video", "image", "text"),
        metrics=("cosine_margin", "cluster_purity"),
        status="ready",
        notes=("Use RAVDESS starter downloads plus extracted video frames.",),
    ),
    ExperimentSpec(
        id="text-to-media-retrieval",
        name="Text to Media Retrieval",
        question="Can text emotion prompts retrieve matching media across modalities?",
        datasets=("ravdess", "meld", "ferplus"),
        modalities=("text", "image", "audio", "video"),
        metrics=("recall_at_1", "recall_at_5", "mrr"),
        status="ready",
    ),
    ExperimentSpec(
        id="linear-probe-emotion-classification",
        name="Linear Probe Emotion Classification",
        question="How linearly separable are emotion labels in the embedding space?",
        datasets=("ravdess", "ferplus"),
        modalities=("audio", "video", "image"),
        metrics=("macro_f1", "balanced_accuracy"),
        status="ready",
    ),
    ExperimentSpec(
        id="cross-dataset-generalization",
        name="Cross Dataset Generalization",
        question="Do embeddings trained or tuned on one source transfer to another?",
        datasets=("ravdess", "meld", "iemocap"),
        modalities=("audio", "video", "text"),
        metrics=("macro_f1", "recall_at_5"),
        status="blocked",
        notes=("Blocked until IEMOCAP access is approved.",),
    ),
    ExperimentSpec(
        id="valence-arousal-regression",
        name="Valence Arousal Regression",
        question="Do embeddings preserve dimensional affect structure?",
        datasets=("affectnet", "iemocap"),
        modalities=("image", "audio", "video", "text"),
        metrics=("pearson_r", "mae"),
        status="blocked",
        notes=("Blocked until AffectNet or IEMOCAP is available locally.",),
    ),
    ExperimentSpec(
        id="human-spotcheck-review",
        name="Human Spot Check Review",
        question="Can a reviewer explain failure cases using media previews and ontology links?",
        datasets=("ravdess", "meld", "ferplus"),
        modalities=("image", "audio", "video", "text"),
        metrics=("review_coverage", "issue_count"),
        status="ready",
    ),
)


def supported_modalities_for_datasets(dataset_ids: tuple[str, ...]) -> set[str]:
    supported: set[str] = set()
    for dataset_id in dataset_ids:
        supported.update(get_dataset(dataset_id).all_modalities)
    return supported
