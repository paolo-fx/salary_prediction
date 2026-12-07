"""Read and validate the YAML dataset catalog via OmegaConf."""
from pathlib import Path
from omegaconf import OmegaConf
from salary_prediction.commons.utils import project_root

REQUIRED = ("name", "raw_path", "processed_path", "delta_path", "target_column", "test_size", "random_seed")


def load_dataset_catalog(path: str | Path | None = None):
    path = Path(path) if path is not None else project_root() / "confs" / "data_catalog.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset catalog not found: {path}")
    catalog = OmegaConf.load(path)
    if OmegaConf.select(catalog, "datasets.adult") is None:
        raise ValueError("Missing required catalog section: datasets.adult")
    for key in REQUIRED:
        if OmegaConf.select(catalog, f"datasets.adult.{key}") is None:
            raise ValueError(f"Missing required catalog key: datasets.adult.{key}")
    return catalog
