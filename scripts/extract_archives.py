from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.extraction import extract_archive, extract_archives, find_archives


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract zip and tar archives under a raw data folder."
    )
    parser.add_argument(
        "--input",
        default="data/raw",
        help="Folder to scan for archives.",
    )
    parser.add_argument(
        "--archive",
        action="append",
        default=[],
        help="Specific archive path to extract. Repeat as needed.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract even if destination already has files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be extracted without changing files.",
    )
    args = parser.parse_args()

    if args.archive:
        archives = [Path(archive) for archive in args.archive]
    else:
        archives = find_archives(args.input)

    if not archives:
        print("No archives found.")
        return

    if args.dry_run:
        for archive in archives:
            print(archive.as_posix())
        return

    if args.archive:
        results = [extract_archive(archive, overwrite=args.overwrite) for archive in archives]
    else:
        results = extract_archives(args.input, overwrite=args.overwrite)

    for result in results:
        print(
            "{status}: {archive} -> {destination}".format(
                status=result.status,
                archive=result.archive_path,
                destination=result.destination_path,
            )
        )


if __name__ == "__main__":
    main()
