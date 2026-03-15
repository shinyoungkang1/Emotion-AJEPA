import json

from backend.app.ingest_ravdess import ingest_ravdess
from backend.app.manifests import write_jsonl


def test_ingest_ravdess_groups_modalities_and_maps_labels(tmp_path) -> None:
    raw_root = tmp_path / "ravdess"
    actor_dir = raw_root / "Actor_01"
    actor_dir.mkdir(parents=True)

    audio_path = actor_dir / "03-01-03-01-01-01-01.wav"
    video_path = actor_dir / "02-01-03-01-01-01-01.mp4"
    calm_path = actor_dir / "03-01-02-01-01-01-02.wav"
    audio_path.write_text("audio", encoding="utf-8")
    video_path.write_text("video", encoding="utf-8")
    calm_path.write_text("audio", encoding="utf-8")

    samples = ingest_ravdess(raw_root)
    assert len(samples) == 2

    joy_sample = next(sample for sample in samples if sample.source_label == "happy")
    assert joy_sample.canonical_label_core7 == "joy"
    assert joy_sample.auxiliary_label is None
    assert joy_sample.modality_paths.audio == audio_path.as_posix()
    assert joy_sample.modality_paths.video == video_path.as_posix()
    assert joy_sample.text == "Kids are talking by the door."
    assert joy_sample.split == "train"
    assert joy_sample.metadata["vocal_channel"] == "speech"

    calm_sample = next(sample for sample in samples if sample.source_label == "calm")
    assert calm_sample.canonical_label_core7 is None
    assert calm_sample.auxiliary_label == "calm"


def test_write_ravdess_manifest_jsonl(tmp_path) -> None:
    raw_root = tmp_path / "ravdess"
    actor_dir = raw_root / "Actor_22"
    actor_dir.mkdir(parents=True)
    (actor_dir / "03-01-05-01-01-01-22.wav").write_text("audio", encoding="utf-8")

    samples = ingest_ravdess(raw_root)
    output_path = write_jsonl(samples, tmp_path / "ravdess.jsonl")
    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]

    assert rows[0]["sample_id"] == "ravdess:01-05-01-01-01-22"
    assert rows[0]["canonical_label_core7"] == "anger"
    assert rows[0]["split"] == "test"
