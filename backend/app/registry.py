from __future__ import annotations

from pathlib import Path

from .domain import DatasetSource, DownloadAsset, SourceLink


DATASET_SOURCES: dict[str, DatasetSource] = {
    "ravdess": DatasetSource(
        id="ravdess",
        name="RAVDESS",
        native_modalities=("audio", "video"),
        derived_modalities=("image", "text"),
        access="public",
        license="CC BY-NC-SA 4.0",
        recommended_use="Starter benchmark for acted audio/video emotion.",
        size_hint="~25 GB full archive, ~424 MB for audio-only starter assets.",
        links=(
            SourceLink(
                label="Zenodo record",
                url="https://zenodo.org/records/1188976",
            ),
        ),
        assets=(
            DownloadAsset(
                id="ravdess-audio-speech",
                filename="Audio_Speech_Actors_01-24.zip",
                url=(
                    "https://zenodo.org/records/1188976/files/"
                    "Audio_Speech_Actors_01-24.zip?download=1"
                ),
                size_hint="208.5 MB",
                profile="starter",
            ),
            DownloadAsset(
                id="ravdess-audio-song",
                filename="Audio_Song_Actors_01-24.zip",
                url=(
                    "https://zenodo.org/records/1188976/files/"
                    "Audio_Song_Actors_01-24.zip?download=1"
                ),
                size_hint="225.5 MB",
                profile="starter",
            ),
            DownloadAsset(
                id="ravdess-full-archive",
                filename="ravdess_full_archive.zip",
                url="https://zenodo.org/api/records/1188976/files-archive",
                size_hint="25.6 GB",
                profile="full",
            ),
        ),
        notes=(
            "Use starter assets first for quick audio experiments.",
            "Extract still frames from video if you want an aligned image benchmark.",
        ),
    ),
    "meld": DatasetSource(
        id="meld",
        name="MELD",
        native_modalities=("audio", "video", "text"),
        derived_modalities=("image",),
        access="public",
        license="See project distribution terms",
        recommended_use="Conversation-level multimodal emotion in the wild.",
        size_hint="Single raw tarball download.",
        links=(
            SourceLink(
                label="Project site",
                url="https://affective-meld.github.io/",
            ),
            SourceLink(
                label="GitHub",
                url="https://github.com/declare-lab/MELD",
            ),
        ),
        assets=(
            DownloadAsset(
                id="meld-raw",
                filename="MELD.Raw.tar.gz",
                url="https://web.eecs.umich.edu/~mihalcea/downloads/MELD.Raw.tar.gz",
                size_hint="Raw archive",
                profile="starter",
            ),
        ),
        notes=(
            "Use raw utterance clips for audio/video and transcripts for text retrieval.",
        ),
    ),
    "iemocap": DatasetSource(
        id="iemocap",
        name="IEMOCAP",
        native_modalities=("audio", "video", "text"),
        access="gated",
        license="Research release agreement",
        recommended_use="High-value multimodal benchmark after access approval.",
        size_hint="~12 hours of audiovisual data.",
        links=(
            SourceLink(
                label="Release page",
                url="https://sail.usc.edu/iemocap/iemocap_release.htm",
            ),
            SourceLink(
                label="Dataset home",
                url="https://sail.usc.edu/iemocap/",
            ),
        ),
        notes=(
            "Request access via the USC electronic release form.",
            "Useful for both categorical emotions and dimensional labels.",
        ),
    ),
    "affectnet": DatasetSource(
        id="affectnet",
        name="AffectNet",
        native_modalities=("image",),
        derived_modalities=("text",),
        access="gated",
        license="Research-only agreement",
        recommended_use="Best still-image benchmark once access is approved.",
        size_hint="~1M images overall, ~440K manually annotated.",
        links=(
            SourceLink(
                label="Dataset page",
                url="https://www.mohammadmahoor.com/pages/databases/affectnet/",
            ),
            SourceLink(
                label="Request form",
                url="https://mohammadmahoor.com/pages/databases/affectnet/forms/affectnet/",
            ),
        ),
        notes=(
            "Use after the initial RAVDESS and MELD pipeline is stable.",
        ),
    ),
    "ferplus": DatasetSource(
        id="ferplus",
        name="FER+",
        native_modalities=("image",),
        derived_modalities=("text",),
        access="manual",
        license="Annotations public, original FER2013 images via Kaggle terms",
        recommended_use="Lightweight image fallback with emotion label distributions.",
        size_hint="Small annotations plus FER2013 source images.",
        links=(
            SourceLink(
                label="FER+ annotations repo",
                url="https://github.com/microsoft/FERPlus",
            ),
            SourceLink(
                label="FER2013 Kaggle challenge",
                url=(
                    "https://www.kaggle.com/c/"
                    "challenges-in-representation-learning-facial-expression-recognition-challenge/data"
                ),
            ),
        ),
        notes=(
            "Download FER2013 from Kaggle after accepting terms.",
            "Then merge it with FER+ annotations using the repo tooling or your own converter.",
        ),
    ),
}


def list_dataset_ids() -> tuple[str, ...]:
    return tuple(DATASET_SOURCES.keys())


def get_dataset(dataset_id: str) -> DatasetSource:
    try:
        return DATASET_SOURCES[dataset_id]
    except KeyError as exc:
        raise KeyError(f"Unknown dataset: {dataset_id}") from exc


def _dataset_root(root: str | Path, dataset_id: str) -> Path:
    return Path(root) / dataset_id


def build_download_plan(
    dataset_ids: tuple[str, ...],
    root: str | Path = "data/raw",
) -> dict[str, dict[str, object]]:
    plan: dict[str, dict[str, object]] = {}
    for dataset_id in dataset_ids:
        dataset = get_dataset(dataset_id)
        dataset_root = _dataset_root(root, dataset_id)
        plan[dataset_id] = {
            "dataset": dataset,
            "root": str(dataset_root),
            "assets": [
                {
                    "id": asset.id,
                    "filename": asset.filename,
                    "url": asset.url,
                    "size_hint": asset.size_hint,
                    "profile": asset.profile,
                    "local_path": str(dataset_root / asset.filename),
                }
                for asset in dataset.assets
            ],
            "notes": list(dataset.notes),
        }
    return plan


def build_shell_commands(
    dataset_ids: tuple[str, ...],
    root: str | Path = "data/raw",
) -> list[str]:
    commands: list[str] = []
    plan = build_download_plan(dataset_ids, root=root)
    for dataset_id in dataset_ids:
        item = plan[dataset_id]
        commands.append(f"mkdir -p {item['root']}")
        for asset in item["assets"]:
            commands.append(
                'curl -L "{url}" -o {path}'.format(
                    url=asset["url"],
                    path=asset["local_path"],
                )
            )
    return commands


def build_powershell_commands(
    dataset_ids: tuple[str, ...],
    root: str | Path = "data/raw",
) -> list[str]:
    commands: list[str] = []
    plan = build_download_plan(dataset_ids, root=root)
    for dataset_id in dataset_ids:
        item = plan[dataset_id]
        commands.append(
            f'New-Item -ItemType Directory -Force -Path "{item["root"]}" | Out-Null'
        )
        for asset in item["assets"]:
            commands.append(
                'Invoke-WebRequest -Uri "{url}" -OutFile "{path}"'.format(
                    url=asset["url"],
                    path=asset["local_path"],
                )
            )
    return commands
