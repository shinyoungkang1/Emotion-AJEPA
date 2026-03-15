from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .label_mapping import resolve_label_mapping
from .manifests import MediaPaths, NormalizedSample
from .registry import get_dataset


RAVDESS_EMOTION_BY_CODE = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

RAVDESS_STATEMENT_BY_CODE = {
    "01": "Kids are talking by the door.",
    "02": "Dogs are sitting by the door.",
}

RAVDESS_MODALITY_BY_CODE = {
    "01": "full-av",
    "02": "video-only",
    "03": "audio-only",
}

RAVDESS_VOCAL_CHANNEL_BY_CODE = {
    "01": "speech",
    "02": "song",
}


def _actor_split(actor_id: int) -> str:
    if actor_id <= 18:
        return "train"
    if actor_id <= 21:
        return "validation"
    return "test"


def _actor_gender(actor_id: int) -> str:
    return "female" if actor_id % 2 == 0 else "male"


def _parse_filename(path: Path) -> dict[str, str]:
    parts = path.stem.split("-")
    if len(parts) != 7 or not all(part.isdigit() for part in parts):
        raise ValueError(f"Unrecognized RAVDESS filename: {path.name}")
    modality, vocal_channel, emotion, intensity, statement, repetition, actor = parts
    return {
        "modality_code": modality,
        "vocal_channel_code": vocal_channel,
        "emotion_code": emotion,
        "intensity_code": intensity,
        "statement_code": statement,
        "repetition_code": repetition,
        "actor_code": actor,
    }


def _group_key(parsed: dict[str, str]) -> str:
    return "-".join(
        [
            parsed["vocal_channel_code"],
            parsed["emotion_code"],
            parsed["intensity_code"],
            parsed["statement_code"],
            parsed["repetition_code"],
            parsed["actor_code"],
        ]
    )


def _iter_ravdess_files(raw_root: Path) -> list[Path]:
    candidates = [
        path
        for path in raw_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".wav", ".mp4"}
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No RAVDESS media files found under {raw_root.as_posix()}"
        )
    return sorted(candidates)


def ingest_ravdess(raw_root: str | Path) -> list[NormalizedSample]:
    raw_root = Path(raw_root)
    dataset = get_dataset("ravdess")
    grouped: dict[str, dict[str, object]] = defaultdict(
        lambda: {"files": [], "parsed": None}
    )

    for path in _iter_ravdess_files(raw_root):
        parsed = _parse_filename(path)
        key = _group_key(parsed)
        grouped[key]["files"].append(path)
        grouped[key]["parsed"] = parsed

    samples: list[NormalizedSample] = []
    for key in sorted(grouped):
        item = grouped[key]
        parsed = item["parsed"]
        files = item["files"]
        actor_id = int(parsed["actor_code"])
        source_label = RAVDESS_EMOTION_BY_CODE[parsed["emotion_code"]]
        mapping = resolve_label_mapping("ravdess", source_label)

        audio_path = None
        video_path = None
        embedded_audio_in_video = False
        source_files: list[str] = []
        modality_codes_present: list[str] = []

        for path in sorted(files):
            source_files.append(path.as_posix())
            modality_code = _parse_filename(path)["modality_code"]
            modality_codes_present.append(modality_code)
            modality_kind = RAVDESS_MODALITY_BY_CODE[modality_code]
            if modality_kind == "audio-only":
                audio_path = path.as_posix()
            elif modality_kind == "video-only":
                video_path = path.as_posix()
            elif modality_kind == "full-av":
                video_path = path.as_posix()
                if audio_path is None:
                    audio_path = path.as_posix()
                embedded_audio_in_video = True

        samples.append(
            NormalizedSample(
                sample_id=f"ravdess:{key}",
                dataset_id="ravdess",
                split=_actor_split(actor_id),
                source_label=source_label,
                canonical_label_core7=mapping.canonical_label,
                auxiliary_label=mapping.auxiliary_label,
                text=RAVDESS_STATEMENT_BY_CODE.get(parsed["statement_code"]),
                speaker_id=parsed["actor_code"],
                utterance_id=key,
                modality_paths=MediaPaths(audio=audio_path, video=video_path),
                license=dataset.license,
                provenance={
                    "raw_root": raw_root.as_posix(),
                    "group_key": key,
                },
                metadata={
                    "source_files": source_files,
                    "modality_codes_present": modality_codes_present,
                    "vocal_channel": RAVDESS_VOCAL_CHANNEL_BY_CODE[
                        parsed["vocal_channel_code"]
                    ],
                    "emotion_intensity": (
                        "normal" if parsed["intensity_code"] == "01" else "strong"
                    ),
                    "statement_code": parsed["statement_code"],
                    "repetition_code": parsed["repetition_code"],
                    "actor_gender": _actor_gender(actor_id),
                    "audio_embedded_in_video": embedded_audio_in_video,
                },
            )
        )

    return samples
