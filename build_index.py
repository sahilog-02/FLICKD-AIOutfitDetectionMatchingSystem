"""Script to build FAISS index from catalog"""

import argparse

from src.config import load_config
from src.pipeline import Pipeline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS index from catalog")
    parser.add_argument("--catalog-path", help="Path to catalog CSV file")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild even if index exists")
    args = parser.parse_args()

    pipeline = Pipeline(load_config())
    if pipeline.faiss_index.is_built and not args.force_rebuild:
        print("Index already exists. Use --force-rebuild to rebuild.")
    else:
        count = pipeline.build_index(args.catalog_path)
        print(f"Index built with {count} products: {pipeline.index_path}")
