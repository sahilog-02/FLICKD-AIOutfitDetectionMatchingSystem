"""Script to process every video in a dataset's videos/ folder"""

import argparse
import json
import sys
from pathlib import Path

from src.config import load_config
from src.pipeline import Pipeline

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}


def process_all_videos(dataset_dir: str, output_dir: str, pipeline: Pipeline) -> list:
    """Process each video, writing one JSON per video plus all_results.json"""
    videos_dir = Path(dataset_dir) / "videos"
    if not videos_dir.exists():
        raise FileNotFoundError(f"Videos directory not found: {videos_dir}")
    videos = sorted(p for p in videos_dir.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
    print(f"Found {len(videos)} videos to process")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    results = []
    for i, video in enumerate(videos, 1):
        print(f"[{i}/{len(videos)}] Processing {video.stem}...")
        try:
            result = pipeline.process(str(video), video.stem)
        except Exception as e:  # one bad video must not stop the batch
            print(f"  Error: {e}")
            result = {"video_id": video.stem, "error": str(e), "vibes": [], "products": []}
        results.append(result)
        (output_path / f"{video.stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    combined = output_path / "all_results.json"
    combined.write_text(json.dumps(results, indent=2), encoding="utf-8")
    failed = sum("error" in r for r in results)
    print(f"Processed {len(results) - failed} videos, {failed} failed. Results in {combined}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process every video in <dataset-dir>/videos")
    parser.add_argument("--dataset-dir", required=True, help="Folder containing videos/")
    parser.add_argument("--output-dir", default="results", help="Directory to save results")
    args = parser.parse_args()

    results = process_all_videos(args.dataset_dir, args.output_dir, Pipeline(load_config()))
    sys.exit(any("error" in r for r in results))
