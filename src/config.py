"""Configuration loading"""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).parent.parent


def load_config() -> dict:
    """Load config/config.yaml, resolving its file paths against the project root"""
    with open(PROJECT_ROOT / "config" / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    for section, key in [
        (config["models"]["yolo"], "model_path"),
        (config["matching"], "faiss_index_path"),
        (config["matching"], "catalog_metadata_path"),
        (config["paths"], "catalog_dir"),
    ]:
        section[key] = str(PROJECT_ROOT / section[key])
    return config
