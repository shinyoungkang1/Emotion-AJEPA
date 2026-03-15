from __future__ import annotations

import json
import math
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any


VERTEX_MULTIMODAL_MODEL = "gemini-embedding-2-preview"
VERTEX_SUPPORTED_MODALITIES: tuple[str, ...] = ("text", "image", "audio", "video", "pdf")
VERTEX_MAX_VIDEO_WITH_AUDIO_SECONDS = 80.0
VERTEX_MAX_VIDEO_WITHOUT_AUDIO_SECONDS = 120.0
VERTEX_MAX_AUDIO_SECONDS = 80.0
VERTEX_MAX_TEXT_TOKENS = 8192
VERTEX_OUTPUT_DIMENSION = 3072


@dataclass(frozen=True)
class PlannedEmbeddingItem:
    sample_id: str
    dataset_id: str
    label: str
    modality: str
    source_path: str | None = None
    text: str | None = None
    duration_seconds: float | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "dataset_id": self.dataset_id,
            "label": self.label,
            "modality": self.modality,
            "source_path": self.source_path,
            "text": self.text,
            "duration_seconds": self.duration_seconds,
            "reason": self.reason,
        }


def load_manifest_rows(paths: list[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                rows.append(json.loads(line))
    return rows


def _parse_timecode(value: str | None) -> float | None:
    if not value:
        return None
    parts = value.strip().split(":")
    if len(parts) != 3:
        return None
    hours, minutes, seconds = parts
    seconds = seconds.replace(",", ".")
    try:
        delta = timedelta(
            hours=int(hours),
            minutes=int(minutes),
            seconds=float(seconds),
        )
    except ValueError:
        return None
    return delta.total_seconds()


def estimate_duration_seconds(row: dict[str, Any]) -> float | None:
    metadata = row.get("metadata", {})
    start_time = _parse_timecode(metadata.get("start_time"))
    end_time = _parse_timecode(metadata.get("end_time"))
    if start_time is not None and end_time is not None and end_time >= start_time:
        return end_time - start_time
    return None


def ffprobe_duration_seconds(path: str | Path) -> float | None:
    try:
        output = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None

    try:
        return float(output)
    except ValueError:
        return None


def text_token_count(text: str | None) -> int:
    if not text:
        return 0
    return len(text.split())


def plan_vertex_items(
    rows: list[dict[str, Any]],
    video_with_audio_max_seconds: float = VERTEX_MAX_VIDEO_WITH_AUDIO_SECONDS,
    video_without_audio_max_seconds: float = VERTEX_MAX_VIDEO_WITHOUT_AUDIO_SECONDS,
    audio_max_seconds: float = VERTEX_MAX_AUDIO_SECONDS,
) -> tuple[list[PlannedEmbeddingItem], list[PlannedEmbeddingItem]]:
    eligible: list[PlannedEmbeddingItem] = []
    blocked: list[PlannedEmbeddingItem] = []

    for row in rows:
        label = row.get("canonical_label_core7") or f"aux:{row.get('auxiliary_label')}"
        modality_paths = row.get("modality_paths", {})
        text = row.get("text")

        if text:
            if text_token_count(text) <= VERTEX_MAX_TEXT_TOKENS:
                eligible.append(
                    PlannedEmbeddingItem(
                        sample_id=row["sample_id"],
                        dataset_id=row["dataset_id"],
                        label=label,
                        modality="text",
                        text=text,
                    )
                )
            else:
                blocked.append(
                    PlannedEmbeddingItem(
                        sample_id=row["sample_id"],
                        dataset_id=row["dataset_id"],
                        label=label,
                        modality="text",
                        text=text,
                        reason="text exceeds Vertex multimodal text token guideline",
                    )
                )

        video_path = modality_paths.get("video")
        if video_path:
            duration_seconds = estimate_duration_seconds(row)
            if duration_seconds is None:
                duration_seconds = ffprobe_duration_seconds(video_path)
            has_audio_track = bool(
                row.get("metadata", {}).get("audio_embedded_in_video")
                or modality_paths.get("audio") == video_path
            )
            max_video_seconds = (
                video_with_audio_max_seconds
                if has_audio_track
                else video_without_audio_max_seconds
            )

            if duration_seconds is None:
                blocked.append(
                    PlannedEmbeddingItem(
                        sample_id=row["sample_id"],
                        dataset_id=row["dataset_id"],
                        label=label,
                        modality="video",
                        source_path=video_path,
                        reason="unable to determine video duration",
                    )
                )
            elif duration_seconds <= max_video_seconds:
                eligible.append(
                    PlannedEmbeddingItem(
                        sample_id=row["sample_id"],
                        dataset_id=row["dataset_id"],
                        label=label,
                        modality="video",
                        source_path=video_path,
                        duration_seconds=duration_seconds,
                        reason=(
                            "video contains audio and will be embedded jointly"
                            if has_audio_track
                            else "video has no detected audio track"
                        ),
                    )
                )
            else:
                blocked.append(
                    PlannedEmbeddingItem(
                        sample_id=row["sample_id"],
                        dataset_id=row["dataset_id"],
                        label=label,
                        modality="video",
                        source_path=video_path,
                        duration_seconds=duration_seconds,
                        reason=(
                            "video exceeds Gemini Embedding 2 duration limit "
                            f"for {'video-with-audio' if has_audio_track else 'video-only'}"
                        ),
                    )
                )

        audio_path = modality_paths.get("audio")
        if audio_path and audio_path != video_path:
            duration_seconds = ffprobe_duration_seconds(audio_path)
            if duration_seconds is None:
                blocked.append(
                    PlannedEmbeddingItem(
                        sample_id=row["sample_id"],
                        dataset_id=row["dataset_id"],
                        label=label,
                        modality="audio",
                        source_path=audio_path,
                        reason="unable to determine audio duration",
                    )
                )
            elif duration_seconds <= audio_max_seconds:
                eligible.append(
                    PlannedEmbeddingItem(
                        sample_id=row["sample_id"],
                        dataset_id=row["dataset_id"],
                        label=label,
                        modality="audio",
                        source_path=audio_path,
                        duration_seconds=duration_seconds,
                    )
                )
            else:
                blocked.append(
                    PlannedEmbeddingItem(
                        sample_id=row["sample_id"],
                        dataset_id=row["dataset_id"],
                        label=label,
                        modality="audio",
                        source_path=audio_path,
                        duration_seconds=duration_seconds,
                        reason="audio exceeds Gemini Embedding 2 duration limit",
                    )
                )

        image_path = modality_paths.get("image")
        if image_path:
            eligible.append(
                PlannedEmbeddingItem(
                    sample_id=row["sample_id"],
                    dataset_id=row["dataset_id"],
                    label=label,
                    modality="image",
                    source_path=image_path,
                )
            )

    return eligible, blocked


def build_smoke_test(
    eligible_items: list[PlannedEmbeddingItem],
    per_label_per_modality: int = 2,
    include_auxiliary_labels: bool = False,
) -> list[PlannedEmbeddingItem]:
    grouped: dict[tuple[str, str], list[PlannedEmbeddingItem]] = defaultdict(list)
    for item in eligible_items:
        if not include_auxiliary_labels and item.label.startswith("aux:"):
            continue
        grouped[(item.modality, item.label)].append(item)

    smoke_items: list[PlannedEmbeddingItem] = []
    for key in sorted(grouped):
        smoke_items.extend(grouped[key][:per_label_per_modality])
    return smoke_items


def summarize_plan(
    eligible_items: list[PlannedEmbeddingItem],
    blocked_items: list[PlannedEmbeddingItem],
    smoke_items: list[PlannedEmbeddingItem],
    batch_size: int,
    audio_max_seconds: float = VERTEX_MAX_AUDIO_SECONDS,
    video_with_audio_max_seconds: float = VERTEX_MAX_VIDEO_WITH_AUDIO_SECONDS,
    video_without_audio_max_seconds: float = VERTEX_MAX_VIDEO_WITHOUT_AUDIO_SECONDS,
    output_dimension: int = VERTEX_OUTPUT_DIMENSION,
) -> dict[str, Any]:
    eligible_by_modality = Counter(item.modality for item in eligible_items)
    blocked_by_modality = Counter(item.modality for item in blocked_items)
    smoke_by_modality = Counter(item.modality for item in smoke_items)
    total_video_seconds = sum(
        item.duration_seconds or 0.0 for item in eligible_items if item.modality == "video"
    )

    return {
        "model": VERTEX_MULTIMODAL_MODEL,
        "supported_modalities": list(VERTEX_SUPPORTED_MODALITIES),
        "video_with_audio_max_seconds": video_with_audio_max_seconds,
        "video_without_audio_max_seconds": video_without_audio_max_seconds,
        "audio_max_seconds": audio_max_seconds,
        "output_dimension": output_dimension,
        "eligible_by_modality": dict(eligible_by_modality),
        "blocked_by_modality": dict(blocked_by_modality),
        "smoke_by_modality": dict(smoke_by_modality),
        "total_eligible_items": len(eligible_items),
        "total_blocked_items": len(blocked_items),
        "total_smoke_items": len(smoke_items),
        "client_batch_size": batch_size,
        "estimated_client_batches": math.ceil(len(eligible_items) / batch_size)
        if eligible_items
        else 0,
        "eligible_video_seconds": round(total_video_seconds, 2),
        "notes": [
            "Client-side batching improves throughput but does not reduce billable work.",
            "Gemini Embedding 2 batch prediction is not supported, so batching here is client-side request scheduling only.",
            "Keep output_dimensionality fixed at 3072 for comparable runs.",
            "Do not pass transcript text as contextual text when benchmarking pure audio or pure video embeddings.",
        ],
    }


def render_markdown_report(summary: dict[str, Any], smoke_items: list[PlannedEmbeddingItem]) -> str:
    lines = [
        "# Vertex Embedding Preflight",
        "",
        f"- model: `{summary['model']}`",
        f"- supported modalities: `{', '.join(summary['supported_modalities'])}`",
        f"- output dimension: `{summary['output_dimension']}`",
        f"- eligible items: `{summary['total_eligible_items']}`",
        f"- blocked items: `{summary['total_blocked_items']}`",
        f"- smoke items: `{summary['total_smoke_items']}`",
        f"- client batch size: `{summary['client_batch_size']}`",
        f"- estimated client batches: `{summary['estimated_client_batches']}`",
        f"- eligible video seconds: `{summary['eligible_video_seconds']}`",
        f"- audio max seconds: `{summary['audio_max_seconds']}`",
        f"- video max seconds with audio: `{summary['video_with_audio_max_seconds']}`",
        f"- video max seconds without audio: `{summary['video_without_audio_max_seconds']}`",
        "",
        "## Eligible By Modality",
        "",
    ]

    for modality, count in sorted(summary["eligible_by_modality"].items()):
        lines.append(f"- `{modality}`: `{count}`")

    lines.extend(
        [
            "",
            "## Blocked By Modality",
            "",
        ]
    )
    for modality, count in sorted(summary["blocked_by_modality"].items()):
        lines.append(f"- `{modality}`: `{count}`")

    lines.extend(
        [
            "",
            "## Smoke Test",
            "",
            "This is the small run we should execute before any large job.",
            "",
        ]
    )
    for modality, count in sorted(summary["smoke_by_modality"].items()):
        lines.append(f"- `{modality}`: `{count}`")

    lines.extend(
        [
            "",
            "## First Smoke Items",
            "",
        ]
    )
    for item in smoke_items[:20]:
        lines.append(
            "- `{sample_id}` | `{dataset}` | `{modality}` | `{label}`".format(
                sample_id=item.sample_id,
                dataset=item.dataset_id,
                modality=item.modality,
                label=item.label,
            )
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
        ]
    )
    for note in summary["notes"]:
        lines.append(f"- {note}")

    return "\n".join(lines)
