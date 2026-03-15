from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.vertex_smoke import (
    OrderedWriter,
    evaluate_smoke_embeddings,
    existing_item_keys,
    load_embedding_rows,
    load_smoke_items,
    request_embedding,
    resolve_embed_model,
    resolve_auth_context,
    run_model_canary,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Gemini Embedding 2 smoke test on the planned sample set."
    )
    parser.add_argument(
        "--input",
        default="artifacts/evaluations/vertex_preflight.json",
        help="Preflight JSON containing smoke_items.",
    )
    parser.add_argument(
        "--output",
        default="artifacts/embeddings/gemini_embedding_2_smoke.jsonl",
        help="Output JSONL for embedding rows.",
    )
    parser.add_argument(
        "--summary-output",
        default="artifacts/evaluations/gemini_embedding_2_smoke_summary.json",
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--report-output",
        default="artifacts/reports/gemini_embedding_2_smoke.md",
        help="Output markdown report path.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Client-side concurrency. Batch prediction is not supported for this model.",
    )
    args = parser.parse_args()

    auth_context = resolve_auth_context()
    embed_model = resolve_embed_model()
    canary = run_model_canary(auth_context, embed_model)
    if canary["dimension"] != 3072:
        raise RuntimeError(
            f"Canary for {embed_model} returned {canary['dimension']} dimensions instead of 3072"
        )
    smoke_items = load_smoke_items(args.input)
    completed = existing_item_keys(args.output)
    pending = [
        item for item in smoke_items if (item.sample_id, item.modality) not in completed
    ]

    writer = OrderedWriter(args.output)
    if pending:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(request_embedding, item, auth_context, embed_model): item
                for item in pending
            }
            for future in as_completed(futures):
                row = future.result()
                writer.append(row)
                print(
                    "embedded {sample_id} {modality}".format(
                        sample_id=row["sample_id"],
                        modality=row["modality"],
                    )
                )

    rows = load_embedding_rows(args.output)
    smoke_keys = {(item.sample_id, item.modality) for item in smoke_items}
    rows = [row for row in rows if (row["sample_id"], row["modality"]) in smoke_keys]
    evaluation = evaluate_smoke_embeddings(rows)
    summary = {
        "model": embed_model,
        "output_dimension": 3072,
        "canary": canary,
        "smoke_item_count": len(smoke_items),
        "embedded_item_count": len(rows),
        "workers": args.workers,
        "evaluation": evaluation,
    }

    summary_path = Path(args.summary_output)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_lines = [
        "# Gemini Embedding 2 Smoke Run",
        "",
        f"- model: `{summary['model']}`",
        f"- output dimension: `{summary['output_dimension']}`",
        f"- smoke items: `{summary['smoke_item_count']}`",
        f"- embedded items: `{summary['embedded_item_count']}`",
        f"- workers: `{summary['workers']}`",
        "",
        "## Same vs Different",
        "",
    ]
    for modality, metrics in sorted(evaluation["modality_similarity"].items()):
        report_lines.append(
            "- `{modality}` same_mean=`{same}` different_mean=`{different}` margin=`{margin}`".format(
                modality=modality,
                same=metrics["same_mean"],
                different=metrics["different_mean"],
                margin=metrics["margin"],
            )
        )
    report_lines.extend(["", "## Cross-Modal Top-1", ""])
    for name, metrics in sorted(evaluation["cross_modal_top1"].items()):
        report_lines.append(
            "- `{name}` queries=`{queries}` top1_accuracy=`{acc}`".format(
                name=name,
                queries=metrics["queries"],
                acc=metrics["top1_accuracy"],
            )
        )

    report_path = Path(args.report_output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Wrote {summary_path.as_posix()}")
    print(f"Wrote {report_path.as_posix()}")


if __name__ == "__main__":
    main()
