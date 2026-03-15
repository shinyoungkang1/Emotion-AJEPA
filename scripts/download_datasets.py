from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.registry import (
    build_download_plan,
    build_powershell_commands,
    build_shell_commands,
    list_dataset_ids,
)


def resolve_dataset_ids(requested: Iterable[str]) -> tuple[str, ...]:
    requested = tuple(requested)
    if not requested or "all" in requested:
        return list_dataset_ids()
    return requested


def render_markdown(dataset_ids: tuple[str, ...], root: str) -> str:
    plan = build_download_plan(dataset_ids, root=root)
    lines: list[str] = []
    for dataset_id in dataset_ids:
        item = plan[dataset_id]
        dataset = item["dataset"]
        lines.append(f"## {dataset.name} (`{dataset.id}`)")
        lines.append("")
        lines.append(f"- access: `{dataset.access}`")
        lines.append(f"- modalities: `{', '.join(dataset.all_modalities)}`")
        lines.append(f"- local folder: `{item['root']}`")
        lines.append(f"- recommended use: {dataset.recommended_use}")
        if item["assets"]:
            lines.append("- assets:")
            for asset in item["assets"]:
                lines.append(
                    "  - `{filename}` ({size_hint}) -> `{local_path}`".format(
                        filename=asset["filename"],
                        size_hint=asset["size_hint"],
                        local_path=asset["local_path"],
                    )
                )
        if item["notes"]:
            lines.append("- notes:")
            for note in item["notes"]:
                lines.append(f"  - {note}")
        if dataset.links:
            lines.append("- links:")
            for link in dataset.links:
                lines.append(f"  - {link.label}: {link.url}")
        lines.append("")
    return "\n".join(lines).rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print dataset download commands and manual access notes."
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Dataset id to include. Repeat or pass 'all'.",
    )
    parser.add_argument(
        "--format",
        choices=("shell", "powershell", "json", "markdown"),
        default="shell",
        help="Output format.",
    )
    parser.add_argument(
        "--root",
        default="data/raw",
        help="Local raw data root.",
    )
    args = parser.parse_args()

    dataset_ids = resolve_dataset_ids(args.dataset)

    if args.format == "shell":
        print("\n".join(build_shell_commands(dataset_ids, root=args.root)))
        return

    if args.format == "powershell":
        print("\n".join(build_powershell_commands(dataset_ids, root=args.root)))
        return

    if args.format == "json":
        plan = build_download_plan(dataset_ids, root=args.root)
        serializable = {}
        for dataset_id, item in plan.items():
            dataset = item["dataset"]
            serializable[dataset_id] = {
                "id": dataset.id,
                "name": dataset.name,
                "access": dataset.access,
                "native_modalities": list(dataset.native_modalities),
                "derived_modalities": list(dataset.derived_modalities),
                "recommended_use": dataset.recommended_use,
                "root": item["root"],
                "assets": item["assets"],
                "notes": item["notes"],
                "links": [{"label": link.label, "url": link.url} for link in dataset.links],
            }
        print(json.dumps(serializable, indent=2))
        return

    print(render_markdown(dataset_ids, root=args.root))


if __name__ == "__main__":
    main()
