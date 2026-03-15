from __future__ import annotations

import csv
from pathlib import Path

from .label_mapping import resolve_label_mapping
from .manifests import MediaPaths, NormalizedSample
from .registry import get_dataset


MELD_SPLIT_TO_CSV = {
    "train": "train_sent_emo.csv",
    "validation": "dev_sent_emo.csv",
    "test": "test_sent_emo.csv",
}


def _find_csv(raw_root: Path, filename: str) -> Path:
    matches = sorted(raw_root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {raw_root.as_posix()}")
    return matches[0]


def _infer_path_split(path: Path) -> str | None:
    lowered_parts = [part.lower() for part in path.parts]
    if "train" in lowered_parts:
        return "train"
    if "dev" in lowered_parts or "validation" in lowered_parts:
        return "validation"
    if "test" in lowered_parts:
        return "test"
    return None


def _build_media_index(raw_root: Path) -> dict[tuple[str | None, str], str]:
    index: dict[tuple[str | None, str], str] = {}
    for path in raw_root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".mp4", ".wav", ".mp3"}:
            continue
        split = _infer_path_split(path)
        index[(split, path.name.lower())] = path.as_posix()
        index[(None, path.name.lower())] = path.as_posix()
    return index


def _lookup_media_path(
    media_index: dict[tuple[str | None, str], str],
    split: str,
    filename: str,
) -> str | None:
    return media_index.get((split, filename.lower())) or media_index.get(
        (None, filename.lower())
    )


def ingest_meld(raw_root: str | Path, strict_media: bool = True) -> list[NormalizedSample]:
    raw_root = Path(raw_root)
    dataset = get_dataset("meld")
    media_index = _build_media_index(raw_root)
    samples: list[NormalizedSample] = []

    for split, filename in MELD_SPLIT_TO_CSV.items():
        csv_path = _find_csv(raw_root, filename)
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                dialogue_id = str(row["Dialogue_ID"]).strip()
                utterance_id = str(row["Utterance_ID"]).strip()
                clip_name = f"dia{dialogue_id}_utt{utterance_id}.mp4"
                video_path = _lookup_media_path(media_index, split, clip_name)
                if strict_media and video_path is None:
                    raise FileNotFoundError(
                        f"Missing MELD clip {clip_name} for split {split}"
                    )

                source_label = str(row["Emotion"]).strip().lower()
                mapping = resolve_label_mapping("meld", source_label)
                samples.append(
                    NormalizedSample(
                        sample_id=f"meld:{split}:{dialogue_id}:{utterance_id}",
                        dataset_id="meld",
                        split=split,
                        source_label=source_label,
                        canonical_label_core7=mapping.canonical_label,
                        auxiliary_label=mapping.auxiliary_label,
                        text=str(row.get("Utterance", "")).strip() or None,
                        speaker_id=str(row.get("Speaker", "")).strip() or None,
                        dialogue_id=dialogue_id,
                        utterance_id=utterance_id,
                        modality_paths=MediaPaths(audio=video_path, video=video_path),
                        license=dataset.license,
                        provenance={
                            "raw_root": raw_root.as_posix(),
                            "metadata_csv": csv_path.as_posix(),
                            "clip_name": clip_name,
                        },
                        metadata={
                            "serial_number": str(row.get("Sr No.", "")).strip() or None,
                            "sentiment": str(row.get("Sentiment", "")).strip().lower()
                            or None,
                            "season": str(row.get("Season", "")).strip() or None,
                            "episode": str(row.get("Episode", "")).strip() or None,
                            "start_time": str(row.get("StartTime", "")).strip() or None,
                            "end_time": str(row.get("EndTime", "")).strip() or None,
                            "audio_embedded_in_video": video_path is not None,
                        },
                    )
                )

    return samples
