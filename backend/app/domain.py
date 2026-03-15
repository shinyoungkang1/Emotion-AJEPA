from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Modality = Literal["image", "audio", "video", "text"]
AccessMode = Literal["public", "manual", "gated"]
HttpMethod = Literal["GET", "POST", "PUT", "DELETE"]
CanonicalEmotion = Literal[
    "anger",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "surprise",
]
AuxiliaryEmotion = Literal[
    "calm",
    "contempt",
    "excited",
    "frustrated",
    "non-face",
    "other",
    "unknown",
]
MappingDisposition = Literal["core", "auxiliary", "exclude"]


@dataclass(frozen=True)
class SourceLink:
    label: str
    url: str


@dataclass(frozen=True)
class DownloadAsset:
    id: str
    filename: str
    url: str
    size_hint: str
    profile: str = "default"


@dataclass(frozen=True)
class DatasetSource:
    id: str
    name: str
    native_modalities: tuple[Modality, ...]
    derived_modalities: tuple[Modality, ...] = ()
    access: AccessMode = "public"
    license: str = "unknown"
    recommended_use: str = ""
    size_hint: str = ""
    links: tuple[SourceLink, ...] = ()
    assets: tuple[DownloadAsset, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def all_modalities(self) -> tuple[Modality, ...]:
        return self.native_modalities + tuple(
            modality
            for modality in self.derived_modalities
            if modality not in self.native_modalities
        )


@dataclass(frozen=True)
class ExperimentSpec:
    id: str
    name: str
    question: str
    datasets: tuple[str, ...]
    modalities: tuple[Modality, ...]
    metrics: tuple[str, ...]
    status: Literal["planned", "ready", "blocked"] = "planned"
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ApiRoute:
    method: HttpMethod
    path: str
    summary: str
    tags: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class EmotionLabelMapping:
    dataset_id: str
    source_label: str
    canonical_label: CanonicalEmotion | None
    disposition: MappingDisposition
    auxiliary_label: AuxiliaryEmotion | None = None
    notes: tuple[str, ...] = ()
