from backend.app.vertex_smoke import (
    OUTPUT_DIMENSION,
    SmokeItem,
    build_embed_request,
    evaluate_smoke_embeddings,
    get_gsutil_path,
)


def test_build_embed_request_for_text_sets_3072_dimensions() -> None:
    item = SmokeItem(
        sample_id="s1",
        dataset_id="ravdess",
        label="joy",
        modality="text",
        text="hello world",
    )
    payload = build_embed_request(item)
    assert payload["embedContentConfig"]["outputDimensionality"] == OUTPUT_DIMENSION
    assert payload["content"]["parts"][0]["text"] == "hello world"


def test_evaluate_smoke_embeddings_reports_positive_margin_for_clustered_points() -> None:
    rows = [
        {
            "sample_id": "a1",
            "label": "joy",
            "modality": "text",
            "embedding": [1.0, 0.0],
        },
        {
            "sample_id": "a2",
            "label": "joy",
            "modality": "text",
            "embedding": [0.9, 0.1],
        },
        {
            "sample_id": "b1",
            "label": "sadness",
            "modality": "text",
            "embedding": [0.0, 1.0],
        },
        {
            "sample_id": "b2",
            "label": "sadness",
            "modality": "text",
            "embedding": [0.1, 0.9],
        },
        {
            "sample_id": "a3",
            "label": "joy",
            "modality": "audio",
            "embedding": [1.0, 0.0],
        },
        {
            "sample_id": "b3",
            "label": "sadness",
            "modality": "audio",
            "embedding": [0.0, 1.0],
        },
    ]

    evaluation = evaluate_smoke_embeddings(rows)
    assert evaluation["modality_similarity"]["text"]["margin"] > 0
    assert evaluation["cross_modal_top1"]["text_to_audio"]["top1_accuracy"] == 1.0


def test_get_gsutil_path_prefers_env_override(tmp_path, monkeypatch) -> None:
    gsutil_bin = tmp_path / "gsutil.cmd"
    gsutil_bin.write_text("", encoding="utf-8")
    monkeypatch.setenv("GSUTIL_BIN", str(gsutil_bin))
    assert get_gsutil_path() == str(gsutil_bin)


def test_get_gsutil_path_prefers_posix_binary_over_cmd(monkeypatch) -> None:
    def fake_which(name: str) -> str | None:
        if name == "gsutil":
            return "/usr/bin/gsutil"
        if name == "gsutil.cmd":
            return "/mnt/c/Users/shiny/AppData/Local/Google/Cloud SDK/google-cloud-sdk/bin/gsutil.cmd"
        return None

    monkeypatch.delenv("GSUTIL_BIN", raising=False)
    monkeypatch.setattr("backend.app.vertex_smoke.os.name", "posix")
    monkeypatch.setattr("backend.app.vertex_smoke.shutil.which", fake_which)
    assert get_gsutil_path() == "/usr/bin/gsutil"
