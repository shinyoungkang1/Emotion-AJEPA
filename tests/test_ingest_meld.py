import json

from backend.app.ingest_meld import ingest_meld
from backend.app.manifests import write_jsonl


def _write_csv(path, rows) -> None:
    header = (
        "Sr No.,Utterance,Speaker,Emotion,Sentiment,Dialogue_ID,Utterance_ID,"
        "Season,Episode,StartTime,EndTime\n"
    )
    body = "\n".join(rows) + "\n"
    path.write_text(header + body, encoding="utf-8")


def test_ingest_meld_matches_csv_rows_to_video_clips(tmp_path) -> None:
    raw_root = tmp_path / "meld"
    metadata_dir = raw_root / "data" / "MELD"
    train_dir = raw_root / "train"
    dev_dir = raw_root / "dev"
    test_dir = raw_root / "test"
    metadata_dir.mkdir(parents=True)
    train_dir.mkdir(parents=True)
    dev_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)

    _write_csv(
        metadata_dir / "train_sent_emo.csv",
        ['1,"I am so happy",Ross,joy,positive,6,1,1,2,00:00:01,00:00:03'],
    )
    _write_csv(
        metadata_dir / "dev_sent_emo.csv",
        ['2,"This is bad",Rachel,sadness,negative,7,2,1,3,00:00:05,00:00:07'],
    )
    _write_csv(
        metadata_dir / "test_sent_emo.csv",
        ['3,"What was that?",Monica,surprise,neutral,8,3,1,4,00:00:09,00:00:10'],
    )

    (train_dir / "dia6_utt1.mp4").write_text("video", encoding="utf-8")
    (dev_dir / "dia7_utt2.mp4").write_text("video", encoding="utf-8")
    (test_dir / "dia8_utt3.mp4").write_text("video", encoding="utf-8")

    samples = ingest_meld(raw_root)
    assert len(samples) == 3

    train_sample = next(sample for sample in samples if sample.split == "train")
    assert train_sample.canonical_label_core7 == "joy"
    assert train_sample.text == "I am so happy"
    assert train_sample.modality_paths.video.endswith("dia6_utt1.mp4")
    assert train_sample.modality_paths.audio == train_sample.modality_paths.video


def test_ingest_meld_can_write_manifest(tmp_path) -> None:
    raw_root = tmp_path / "meld"
    metadata_dir = raw_root / "data" / "MELD"
    metadata_dir.mkdir(parents=True)
    _write_csv(
        metadata_dir / "train_sent_emo.csv",
        ['1,"Clip missing",Ross,neutral,neutral,1,0,1,1,00:00:00,00:00:01'],
    )
    _write_csv(metadata_dir / "dev_sent_emo.csv", [])
    _write_csv(metadata_dir / "test_sent_emo.csv", [])

    samples = ingest_meld(raw_root, strict_media=False)
    output_path = write_jsonl(samples, tmp_path / "meld.jsonl")
    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]

    assert rows[0]["sample_id"] == "meld:train:1:0"
    assert rows[0]["canonical_label_core7"] == "neutral"
    assert rows[0]["modality_paths"] == {}
