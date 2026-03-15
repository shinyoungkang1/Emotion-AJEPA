from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.vertex_preflight import (
    build_smoke_test,
    load_manifest_rows,
    plan_vertex_items,
    render_markdown_report,
    summarize_plan,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a cost-aware Vertex embedding preflight and smoke test plan."
    )
    parser.add_argument(
        "--manifest",
        action="append",
        default=["data/curated/ravdess.jsonl", "data/curated/meld.jsonl"],
        help="Manifest path. Repeat to include multiple files.",
    )
    parser.add_argument(
        "--smoke-per-label",
        type=int,
        default=2,
        help="How many eligible items to keep per label per modality for the smoke test.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Client-side request batch size for scheduling.",
    )
    parser.add_argument(
        "--video-with-audio-max-seconds",
        type=float,
        default=80.0,
        help="Gemini Embedding 2 video-with-audio limit to enforce in preflight.",
    )
    parser.add_argument(
        "--video-without-audio-max-seconds",
        type=float,
        default=120.0,
        help="Gemini Embedding 2 video-only limit to enforce in preflight.",
    )
    parser.add_argument(
        "--audio-max-seconds",
        type=float,
        default=80.0,
        help="Gemini Embedding 2 audio limit to enforce in preflight.",
    )
    parser.add_argument(
        "--output-json",
        default="artifacts/evaluations/vertex_preflight.json",
        help="Where to write the machine-readable plan.",
    )
    parser.add_argument(
        "--output-markdown",
        default="artifacts/reports/vertex_preflight.md",
        help="Where to write the markdown report.",
    )
    args = parser.parse_args()

    rows = load_manifest_rows(args.manifest)
    eligible_items, blocked_items = plan_vertex_items(
        rows,
        video_with_audio_max_seconds=args.video_with_audio_max_seconds,
        video_without_audio_max_seconds=args.video_without_audio_max_seconds,
        audio_max_seconds=args.audio_max_seconds,
    )
    smoke_items = build_smoke_test(
        eligible_items,
        per_label_per_modality=args.smoke_per_label,
    )
    summary = summarize_plan(
        eligible_items,
        blocked_items,
        smoke_items,
        batch_size=args.batch_size,
        audio_max_seconds=args.audio_max_seconds,
        video_with_audio_max_seconds=args.video_with_audio_max_seconds,
        video_without_audio_max_seconds=args.video_without_audio_max_seconds,
    )

    payload = {
        "summary": summary,
        "smoke_items": [item.to_dict() for item in smoke_items],
        "blocked_examples": [item.to_dict() for item in blocked_items[:50]],
    }

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    output_markdown = Path(args.output_markdown)
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.write_text(
        render_markdown_report(summary, smoke_items),
        encoding="utf-8",
    )

    print(f"Wrote {output_json.as_posix()}")
    print(f"Wrote {output_markdown.as_posix()}")


if __name__ == "__main__":
    main()
