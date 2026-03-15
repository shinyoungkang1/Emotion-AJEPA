from __future__ import annotations

from .domain import EmotionLabelMapping


CORE_EMOTIONS: tuple[str, ...] = (
    "anger",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "surprise",
)

AUXILIARY_EMOTIONS: tuple[str, ...] = (
    "calm",
    "contempt",
    "excited",
    "frustrated",
    "non-face",
    "other",
    "unknown",
)


def normalize_source_label(label: str) -> str:
    """Normalize dataset-specific labels before lookup."""
    return label.strip().lower().replace("_", "-").replace(" ", "-")


def _core(
    dataset_id: str,
    source_label: str,
    canonical_label: str,
    *notes: str,
) -> EmotionLabelMapping:
    return EmotionLabelMapping(
        dataset_id=dataset_id,
        source_label=source_label,
        canonical_label=canonical_label,
        disposition="core",
        notes=notes,
    )


def _aux(
    dataset_id: str,
    source_label: str,
    auxiliary_label: str,
    *notes: str,
) -> EmotionLabelMapping:
    return EmotionLabelMapping(
        dataset_id=dataset_id,
        source_label=source_label,
        canonical_label=None,
        disposition="auxiliary",
        auxiliary_label=auxiliary_label,
        notes=notes,
    )


DATASET_LABEL_MAPPINGS: dict[str, dict[str, EmotionLabelMapping]] = {
    "ravdess": {
        "neutral": _core("ravdess", "neutral", "neutral"),
        "calm": _aux(
            "ravdess",
            "calm",
            "calm",
            "Keep as source-only because no stable equivalent exists across all datasets.",
        ),
        "happy": _core("ravdess", "happy", "joy"),
        "sad": _core("ravdess", "sad", "sadness"),
        "angry": _core("ravdess", "angry", "anger"),
        "fearful": _core("ravdess", "fearful", "fear"),
        "disgust": _core("ravdess", "disgust", "disgust"),
        "surprised": _core("ravdess", "surprised", "surprise"),
    },
    "meld": {
        "anger": _core("meld", "anger", "anger"),
        "disgust": _core("meld", "disgust", "disgust"),
        "fear": _core("meld", "fear", "fear"),
        "joy": _core("meld", "joy", "joy"),
        "neutral": _core("meld", "neutral", "neutral"),
        "sadness": _core("meld", "sadness", "sadness"),
        "surprise": _core("meld", "surprise", "surprise"),
    },
    "iemocap": {
        "angry": _core("iemocap", "angry", "anger"),
        "anger": _core("iemocap", "anger", "anger"),
        "happy": _core("iemocap", "happy", "joy"),
        "happiness": _core("iemocap", "happiness", "joy"),
        "sad": _core("iemocap", "sad", "sadness"),
        "sadness": _core("iemocap", "sadness", "sadness"),
        "neutral": _core("iemocap", "neutral", "neutral"),
        "fear": _core("iemocap", "fear", "fear"),
        "fearful": _core("iemocap", "fearful", "fear"),
        "surprise": _core("iemocap", "surprise", "surprise"),
        "surprised": _core("iemocap", "surprised", "surprise"),
        "disgust": _core("iemocap", "disgust", "disgust"),
        "excited": _aux(
            "iemocap",
            "excited",
            "excited",
            "Keep separate from joy because activation is high but valence can vary by context.",
        ),
        "frustrated": _aux(
            "iemocap",
            "frustrated",
            "frustrated",
            "Keep separate from anger because the two are often split in IEMOCAP benchmarks.",
        ),
        "frustration": _aux(
            "iemocap",
            "frustration",
            "frustrated",
            "Alias for frustrated.",
        ),
        "other": _aux(
            "iemocap",
            "other",
            "other",
            "Preserve as source-only catchall label.",
        ),
    },
    "affectnet": {
        "neutral": _core("affectnet", "neutral", "neutral"),
        "happy": _core("affectnet", "happy", "joy"),
        "happiness": _core("affectnet", "happiness", "joy"),
        "sad": _core("affectnet", "sad", "sadness"),
        "sadness": _core("affectnet", "sadness", "sadness"),
        "surprise": _core("affectnet", "surprise", "surprise"),
        "fear": _core("affectnet", "fear", "fear"),
        "disgust": _core("affectnet", "disgust", "disgust"),
        "anger": _core("affectnet", "anger", "anger"),
        "contempt": _aux(
            "affectnet",
            "contempt",
            "contempt",
            "Keep source-only instead of forcing it into disgust or anger.",
        ),
        "uncertain": _aux(
            "affectnet",
            "uncertain",
            "unknown",
            "Do not evaluate as a canonical emotion.",
        ),
        "none": _aux(
            "affectnet",
            "none",
            "other",
            "Preserve as source-only non-emotion bucket.",
        ),
        "non-face": _aux(
            "affectnet",
            "non-face",
            "non-face",
            "Preserve for filtering and QA, not core evaluation.",
        ),
        "noface": _aux(
            "affectnet",
            "noface",
            "non-face",
            "Alias for non-face.",
        ),
    },
    "ferplus": {
        "neutral": _core("ferplus", "neutral", "neutral"),
        "happiness": _core("ferplus", "happiness", "joy"),
        "happy": _core("ferplus", "happy", "joy"),
        "surprise": _core("ferplus", "surprise", "surprise"),
        "sadness": _core("ferplus", "sadness", "sadness"),
        "sad": _core("ferplus", "sad", "sadness"),
        "anger": _core("ferplus", "anger", "anger"),
        "angry": _core("ferplus", "angry", "anger"),
        "disgust": _core("ferplus", "disgust", "disgust"),
        "fear": _core("ferplus", "fear", "fear"),
        "contempt": _aux(
            "ferplus",
            "contempt",
            "contempt",
            "Preserve as source-only instead of collapsing into disgust.",
        ),
        "unknown": _aux(
            "ferplus",
            "unknown",
            "unknown",
            "Do not include in core evaluation metrics.",
        ),
        "non-face": _aux(
            "ferplus",
            "non-face",
            "non-face",
            "Use for QA and filtering only.",
        ),
        "no-face": _aux(
            "ferplus",
            "no-face",
            "non-face",
            "Alias for non-face.",
        ),
        "noface": _aux(
            "ferplus",
            "noface",
            "non-face",
            "Alias for non-face.",
        ),
    },
}


def get_dataset_mappings(dataset_id: str) -> dict[str, EmotionLabelMapping]:
    try:
        return DATASET_LABEL_MAPPINGS[dataset_id]
    except KeyError as exc:
        raise KeyError(f"Unknown dataset for label mapping: {dataset_id}") from exc


def resolve_label_mapping(dataset_id: str, source_label: str) -> EmotionLabelMapping:
    normalized = normalize_source_label(source_label)
    mappings = get_dataset_mappings(dataset_id)
    try:
        return mappings[normalized]
    except KeyError as exc:
        raise KeyError(
            f"Unknown label '{source_label}' for dataset '{dataset_id}'"
        ) from exc


def canonical_label_or_none(dataset_id: str, source_label: str) -> str | None:
    return resolve_label_mapping(dataset_id, source_label).canonical_label


def auxiliary_label_or_none(dataset_id: str, source_label: str) -> str | None:
    return resolve_label_mapping(dataset_id, source_label).auxiliary_label
