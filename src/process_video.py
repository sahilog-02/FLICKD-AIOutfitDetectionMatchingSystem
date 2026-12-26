"""Standalone script for processing one video without the API"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.pipeline import Pipeline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process video for fashion detection")
    parser.add_argument("--video-path", required=True, help="Path to video file")
    parser.add_argument("--video-id", help="Video ID (default: file name)")
    parser.add_argument("--caption", default="", help="Video caption (default: read from the .txt file)")
    parser.add_argument("--hashtags", default="", help="Hashtags")
    parser.add_argument("--output", help="Output JSON file path")
    args = parser.parse_args()

    result = Pipeline(load_config()).process(
        video_path=args.video_path,
        video_id=args.video_id or Path(args.video_path).stem,
        caption=args.caption,
        hashtags=args.hashtags,
    )

    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Result saved to {args.output}")
    else:
        print(json.dumps(result, indent=2))
