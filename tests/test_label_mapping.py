from backend.app.label_mapping import (
    AUXILIARY_EMOTIONS,
    CORE_EMOTIONS,
    DATASET_LABEL_MAPPINGS,
    auxiliary_label_or_none,
    canonical_label_or_none,
    resolve_label_mapping,
)


def test_core_and_auxiliary_sets_are_non_empty() -> None:
    assert CORE_EMOTIONS
    assert AUXILIARY_EMOTIONS


def test_every_dataset_has_mappings() -> None:
    assert {"ravdess", "meld", "iemocap", "affectnet", "ferplus"} == set(
        DATASET_LABEL_MAPPINGS
    )


def test_ravdess_and_meld_core_examples_map_cleanly() -> None:
    assert canonical_label_or_none("ravdess", "happy") == "joy"
    assert canonical_label_or_none("ravdess", "fearful") == "fear"
    assert canonical_label_or_none("meld", "sadness") == "sadness"
    assert canonical_label_or_none("meld", "surprise") == "surprise"


def test_auxiliary_labels_are_preserved_without_forced_core_mapping() -> None:
    assert canonical_label_or_none("ravdess", "calm") is None
    assert auxiliary_label_or_none("ravdess", "calm") == "calm"
    assert canonical_label_or_none("iemocap", "excited") is None
    assert auxiliary_label_or_none("iemocap", "excited") == "excited"
    assert canonical_label_or_none("ferplus", "contempt") is None
    assert auxiliary_label_or_none("ferplus", "contempt") == "contempt"


def test_aliases_normalize_to_expected_targets() -> None:
    assert auxiliary_label_or_none("affectnet", "NoFace") == "non-face"
    assert auxiliary_label_or_none("ferplus", "no face") == "non-face"
    assert canonical_label_or_none("ferplus", "Happy") == "joy"


def test_known_core_mappings_only_use_core_set() -> None:
    valid_core = set(CORE_EMOTIONS)
    for dataset_mappings in DATASET_LABEL_MAPPINGS.values():
        for mapping in dataset_mappings.values():
            if mapping.disposition == "core":
                assert mapping.canonical_label in valid_core


def test_auxiliary_mappings_only_use_auxiliary_set() -> None:
    valid_auxiliary = set(AUXILIARY_EMOTIONS)
    for dataset_mappings in DATASET_LABEL_MAPPINGS.values():
        for mapping in dataset_mappings.values():
            if mapping.disposition == "auxiliary":
                assert mapping.auxiliary_label in valid_auxiliary
                assert mapping.canonical_label is None


def test_unknown_mapping_raises_clear_error() -> None:
    try:
        resolve_label_mapping("meld", "calm")
    except KeyError as exc:
        assert "Unknown label" in str(exc)
    else:
        raise AssertionError("Expected a KeyError for an unmapped label")
