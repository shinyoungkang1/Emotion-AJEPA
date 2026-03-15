from backend.app.registry import list_dataset_ids
from experiments.catalog import EXPERIMENT_SPECS, supported_modalities_for_datasets


def test_experiment_ids_are_unique() -> None:
    experiment_ids = [experiment.id for experiment in EXPERIMENT_SPECS]
    assert len(experiment_ids) == len(set(experiment_ids))


def test_experiment_datasets_exist() -> None:
    dataset_ids = set(list_dataset_ids())
    for experiment in EXPERIMENT_SPECS:
        assert set(experiment.datasets).issubset(dataset_ids)


def test_experiment_modalities_are_supported() -> None:
    for experiment in EXPERIMENT_SPECS:
        supported_modalities = supported_modalities_for_datasets(experiment.datasets)
        assert set(experiment.modalities).issubset(supported_modalities)


def test_experiments_define_metrics() -> None:
    for experiment in EXPERIMENT_SPECS:
        assert experiment.metrics
