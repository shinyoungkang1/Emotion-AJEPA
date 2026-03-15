from backend.app.vertex_preflight import (
    build_smoke_test,
    ffprobe_duration_seconds,
    plan_vertex_items,
    summarize_plan,
)


def test_vertex_preflight_allows_audio_only_and_text(monkeypatch) -> None:
    monkeypatch.setattr(
        "backend.app.vertex_preflight.ffprobe_duration_seconds",
        lambda path: 3.5,
    )
    rows = [
        {
            "sample_id": "ravdess:1",
            "dataset_id": "ravdess",
            "canonical_label_core7": "joy",
            "auxiliary_label": None,
            "text": "Kids are talking by the door.",
            "modality_paths": {"audio": "a.wav"},
            "metadata": {},
        }
    ]

    eligible, blocked = plan_vertex_items(rows)

    assert not blocked
    assert {item.modality for item in eligible} == {"audio", "text"}


def test_vertex_preflight_allows_short_video_and_uses_metadata_duration() -> None:
    rows = [
        {
            "sample_id": "meld:1",
            "dataset_id": "meld",
            "canonical_label_core7": "surprise",
            "auxiliary_label": None,
            "text": "What just happened?",
            "modality_paths": {"video": "clip.mp4", "audio": "clip.mp4"},
            "metadata": {"start_time": "00:00:01", "end_time": "00:00:03"},
        }
    ]

    eligible, blocked = plan_vertex_items(rows)

    assert not blocked
    assert {item.modality for item in eligible} == {"text", "video"}
    video_item = next(item for item in eligible if item.modality == "video")
    assert video_item.duration_seconds == 2.0


def test_vertex_preflight_builds_small_smoke_set_and_summary() -> None:
    rows = [
        {
            "sample_id": "meld:joy:1",
            "dataset_id": "meld",
            "canonical_label_core7": "joy",
            "auxiliary_label": None,
            "text": "Happy line",
            "modality_paths": {"video": "joy1.mp4"},
            "metadata": {"start_time": "00:00:00", "end_time": "00:00:02"},
        },
        {
            "sample_id": "meld:joy:2",
            "dataset_id": "meld",
            "canonical_label_core7": "joy",
            "auxiliary_label": None,
            "text": "Happy line again",
            "modality_paths": {"video": "joy2.mp4"},
            "metadata": {"start_time": "00:00:00", "end_time": "00:00:02"},
        },
        {
            "sample_id": "meld:sad:1",
            "dataset_id": "meld",
            "canonical_label_core7": "sadness",
            "auxiliary_label": None,
            "text": "Sad line",
            "modality_paths": {"video": "sad1.mp4"},
            "metadata": {"start_time": "00:00:00", "end_time": "00:00:02"},
        },
    ]

    eligible, blocked = plan_vertex_items(rows)
    smoke = build_smoke_test(eligible, per_label_per_modality=1)
    summary = summarize_plan(eligible, blocked, smoke, batch_size=2)

    assert summary["eligible_by_modality"]["text"] == 3
    assert summary["eligible_by_modality"]["video"] == 3
    assert summary["smoke_by_modality"]["text"] == 2
    assert summary["smoke_by_modality"]["video"] == 2
    assert summary["estimated_client_batches"] == 3
    assert summary["output_dimension"] == 3072


def test_vertex_preflight_blocks_over_limit_video_with_audio() -> None:
    rows = [
        {
            "sample_id": "meld:too-long",
            "dataset_id": "meld",
            "canonical_label_core7": "joy",
            "auxiliary_label": None,
            "text": "Long clip",
            "modality_paths": {"video": "clip.mp4", "audio": "clip.mp4"},
            "metadata": {"start_time": "00:00:00", "end_time": "00:01:25"},
        }
    ]

    eligible, blocked = plan_vertex_items(rows)

    assert {item.modality for item in eligible} == {"text"}
    assert len(blocked) == 1
    assert blocked[0].modality == "video"
    assert blocked[0].duration_seconds == 85.0
