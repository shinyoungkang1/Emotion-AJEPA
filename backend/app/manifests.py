from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class MediaPaths:
    image: str | None = None
    audio: str | None = None
    video: str | None = None


@dataclass(frozen=True)
class NormalizedSample:
    sample_id: str
    dataset_id: str
    split: str
    source_label: str
    canonical_label_core7: str | None
    auxiliary_label: str | None = None
    text: str | None = None
    valence: float | None = None
    arousal: float | None = None
    speaker_id: str | None = None
    dialogue_id: str | None = None
    utterance_id: str | None = None
    modality_paths: MediaPaths = field(default_factory=MediaPaths)
    license: str = ""
    provenance: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["modality_paths"] = {
            key: value
            for key, value in payload["modality_paths"].items()
            if value is not None
        }
        payload["provenance"] = {
            key: value for key, value in payload["provenance"].items() if value is not None
        }
        payload["metadata"] = {
            key: value for key, value in payload["metadata"].items() if value is not None
        }
        return payload


def write_jsonl(samples: Iterable[NormalizedSample], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_dict(), ensure_ascii=True) + "\n")
    return output_path


def path_string(path: str | Path | None) -> str | None:
    if path is None:
        return None
    return Path(path).as_posix()
