from __future__ import annotations

import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path


ARCHIVE_SUFFIXES: tuple[str, ...] = (".zip", ".tar.gz", ".tgz", ".tar")


@dataclass(frozen=True)
class ArchiveExtractionResult:
    archive_path: str
    destination_path: str
    status: str


def archive_suffix(path: str | Path) -> str:
    path = Path(path)
    name = path.name.lower()
    for suffix in ARCHIVE_SUFFIXES:
        if name.endswith(suffix):
            return suffix
    raise ValueError(f"Unsupported archive type: {path.as_posix()}")


def is_archive(path: str | Path) -> bool:
    try:
        archive_suffix(path)
    except ValueError:
        return False
    return True


def default_destination_for_archive(path: str | Path) -> Path:
    path = Path(path)
    suffix = archive_suffix(path)
    if suffix == ".tar.gz":
        stem = path.name[: -len(".tar.gz")]
    elif suffix == ".tgz":
        stem = path.name[: -len(".tgz")]
    else:
        stem = path.name[: -len(suffix)]
    return path.parent / stem


def find_archives(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(
        path for path in root.rglob("*") if path.is_file() and is_archive(path)
    )


def _safe_target(destination: Path, member_name: str) -> Path:
    resolved_target = (destination / member_name).resolve()
    resolved_destination = destination.resolve()
    if resolved_target != resolved_destination and resolved_destination not in resolved_target.parents:
        raise ValueError(
            f"Archive member escapes destination: {member_name} -> {resolved_target.as_posix()}"
        )
    return resolved_target


def _extract_zip(archive_path: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive_path, "r") as handle:
        for member in handle.infolist():
            _safe_target(destination, member.filename)
        handle.extractall(destination)


def _extract_tar(archive_path: Path, destination: Path) -> None:
    with tarfile.open(archive_path, "r:*") as handle:
        for member in handle.getmembers():
            _safe_target(destination, member.name)
        handle.extractall(destination)


def extract_archive(
    archive_path: str | Path,
    destination: str | Path | None = None,
    overwrite: bool = False,
) -> ArchiveExtractionResult:
    archive_path = Path(archive_path)
    destination_path = Path(destination) if destination is not None else default_destination_for_archive(archive_path)

    if destination_path.exists() and any(destination_path.iterdir()) and not overwrite:
        return ArchiveExtractionResult(
            archive_path=archive_path.as_posix(),
            destination_path=destination_path.as_posix(),
            status="skipped",
        )

    destination_path.mkdir(parents=True, exist_ok=True)
    suffix = archive_suffix(archive_path)
    if suffix == ".zip":
        _extract_zip(archive_path, destination_path)
    else:
        _extract_tar(archive_path, destination_path)

    return ArchiveExtractionResult(
        archive_path=archive_path.as_posix(),
        destination_path=destination_path.as_posix(),
        status="extracted",
    )


def extract_archives(
    root: str | Path,
    overwrite: bool = False,
) -> list[ArchiveExtractionResult]:
    results: list[ArchiveExtractionResult] = []
    processed_archives: set[str] = set()

    while True:
        extracted_in_pass = False
        for archive in find_archives(root):
            archive_key = archive.as_posix()
            if archive_key in processed_archives:
                continue
            result = extract_archive(archive, overwrite=overwrite)
            results.append(result)
            processed_archives.add(archive_key)
            if result.status == "extracted":
                extracted_in_pass = True
        if not extracted_in_pass:
            break
    return results
