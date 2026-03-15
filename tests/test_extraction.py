import tarfile
import zipfile

from backend.app.extraction import (
    archive_suffix,
    default_destination_for_archive,
    extract_archives,
    find_archives,
)


def test_archive_suffix_and_default_destination() -> None:
    assert archive_suffix("foo.zip") == ".zip"
    assert archive_suffix("foo.tar.gz") == ".tar.gz"
    assert archive_suffix("foo.tgz") == ".tgz"
    assert default_destination_for_archive("/tmp/foo.zip").as_posix().endswith("/foo")
    assert default_destination_for_archive("/tmp/bar.tar.gz").as_posix().endswith("/bar")


def test_extract_archives_handles_zip_and_tar(tmp_path) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()

    zip_path = raw_root / "sample_zip.zip"
    with zipfile.ZipFile(zip_path, "w") as handle:
        handle.writestr("nested/file.txt", "zip-data")

    tar_path = raw_root / "sample_tar.tar.gz"
    tar_source = tmp_path / "tar_source.txt"
    tar_source.write_text("tar-data", encoding="utf-8")
    with tarfile.open(tar_path, "w:gz") as handle:
        handle.add(tar_source, arcname="folder/file.txt")

    archives = find_archives(raw_root)
    assert [path.name for path in archives] == ["sample_tar.tar.gz", "sample_zip.zip"]

    results = extract_archives(raw_root)
    assert len(results) == 2
    assert (raw_root / "sample_tar" / "folder" / "file.txt").read_text(encoding="utf-8") == "tar-data"
    assert (raw_root / "sample_zip" / "nested" / "file.txt").read_text(encoding="utf-8") == "zip-data"


def test_second_extract_skips_existing_destination(tmp_path) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()

    zip_path = raw_root / "sample.zip"
    with zipfile.ZipFile(zip_path, "w") as handle:
        handle.writestr("file.txt", "zip-data")

    first_result = extract_archives(raw_root)[0]
    second_result = extract_archives(raw_root)[0]

    assert first_result.status == "extracted"
    assert second_result.status == "skipped"


def test_extract_archives_recurses_into_nested_archives(tmp_path) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()

    inner_zip = tmp_path / "inner.zip"
    with zipfile.ZipFile(inner_zip, "w") as handle:
        handle.writestr("leaf/data.txt", "nested-data")

    outer_tar = raw_root / "outer.tar.gz"
    with tarfile.open(outer_tar, "w:gz") as handle:
        handle.add(inner_zip, arcname="bundle/inner.zip")

    results = extract_archives(raw_root)

    assert len(results) == 2
    assert (raw_root / "outer" / "bundle" / "inner" / "leaf" / "data.txt").read_text(
        encoding="utf-8"
    ) == "nested-data"
