from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.ingest_meld import ingest_meld
from backend.app.ingest_ravdess import ingest_ravdess
from backend.app.manifests import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize raw emotion datasets into curated JSONL manifests."
    )
    parser.add_argument(
        "--dataset",
        choices=("ravdess", "meld"),
        required=True,
        help="Dataset to ingest.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Raw dataset root folder.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL manifest path.",
    )
    parser.add_argument(
        "--allow-missing-media",
        action="store_true",
        help="Only for MELD: keep metadata rows even when clips are missing.",
    )
    args = parser.parse_args()

    if args.dataset == "ravdess":
        samples = ingest_ravdess(args.input)
    else:
        samples = ingest_meld(args.input, strict_media=not args.allow_missing_media)

    output_path = write_jsonl(samples, args.output)
    print(f"Wrote {len(samples)} samples to {output_path.as_posix()}")


if __name__ == "__main__":
    main()
