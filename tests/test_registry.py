from backend.app.registry import (
    build_download_plan,
    build_powershell_commands,
    build_shell_commands,
    get_dataset,
    list_dataset_ids,
)


def test_dataset_ids_are_unique_and_non_empty() -> None:
    dataset_ids = list_dataset_ids()
    assert dataset_ids
    assert len(dataset_ids) == len(set(dataset_ids))


def test_public_datasets_have_download_assets() -> None:
    for dataset_id in ("ravdess", "meld"):
        dataset = get_dataset(dataset_id)
        assert dataset.access == "public"
        assert dataset.assets


def test_manual_and_gated_datasets_still_have_links() -> None:
    for dataset_id in ("iemocap", "affectnet", "ferplus"):
        dataset = get_dataset(dataset_id)
        assert dataset.links


def test_download_plan_paths_are_scoped_under_root() -> None:
    plan = build_download_plan(("ravdess", "meld"), root="data/raw")
    for item in plan.values():
        normalized_root = item["root"].replace("\\", "/")
        assert normalized_root.startswith("data/raw/")
        for asset in item["assets"]:
            normalized_path = asset["local_path"].replace("\\", "/")
            assert normalized_path.startswith(normalized_root)
            assert asset["filename"]
            assert asset["url"].startswith("https://")


def test_shell_and_powershell_commands_are_generated() -> None:
    shell_commands = build_shell_commands(("ravdess",), root="data/raw")
    powershell_commands = build_powershell_commands(("ravdess",), root="data/raw")
    assert shell_commands
    assert powershell_commands
    assert shell_commands[0].startswith("mkdir -p ")
    assert powershell_commands[0].startswith("New-Item -ItemType Directory")
