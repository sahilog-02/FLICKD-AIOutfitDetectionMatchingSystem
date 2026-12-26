"""End-to-end video tagging, shared by the API and the command-line scripts"""

import logging
import threading
from pathlib import Path

import pandas as pd

from src.classification import ColorClassifier, VibeClassifier
from src.detection import ClothingDetector, FrameExtractor, YOLODetector, crop_detection
from src.matching import CLIPEncoder, FAISSIndex, ProductMatcher
from src.utils import load_video_metadata

logger = logging.getLogger(__name__)

MIN_CROP_SIZE = 20


class IndexNotBuiltError(RuntimeError):
    """Raised when a video is processed before the catalog index exists"""


def load_catalog(catalog_path: str) -> pd.DataFrame:
    """Read a catalog CSV, resolving local image paths against the CSV's folder"""
    catalog_path = Path(catalog_path)
    if not catalog_path.exists():
        raise FileNotFoundError(f"Catalog file not found: {catalog_path}")

    # Everything stays text so IDs like "007" survive and blanks do not become NaN
    catalog = pd.read_csv(catalog_path, dtype=str, keep_default_na=False)
    if "product_id" not in catalog.columns:
        if "id" in catalog.columns:
            catalog = catalog.rename(columns={"id": "product_id"})
        else:
            catalog["product_id"] = catalog.index.astype(str)
    if "image_url" not in catalog.columns:
        raise ValueError("Catalog missing required column: image_url")

    catalog["image_url"] = [
        url if not url or url.startswith(("http://", "https://")) else str(catalog_path.parent / url)
        for url in catalog["image_url"]
    ]
    return catalog


class Pipeline:
    """Loads every model once and processes videos with them"""

    def __init__(self, config: dict):
        self.config = config
        device = config["models"]["device"]
        if device == "auto":
            device = None

        self._lock = threading.Lock()  # the models are not safe to run concurrently
        self.frame_extractor = FrameExtractor(fps=config["detection"]["frame_extraction_fps"])
        self.yolo_detector = YOLODetector(
            model_path=config["models"]["yolo"]["model_path"],
            confidence_threshold=config["models"]["yolo"]["confidence_threshold"],
            iou_threshold=config["models"]["yolo"]["iou_threshold"],
            device=device,
        )
        self.clothing_detector = ClothingDetector(**config["models"]["clothing"], device=device)
        self.clip_encoder = CLIPEncoder(**config["models"]["clip"], device=device)
        self.vibe_classifier = VibeClassifier(
            clip_encoder=self.clip_encoder,
            top_k=config["vibes"]["top_k_vibes"],
            min_confidence=config["vibes"]["min_confidence"],
        )
        self.color_classifier = ColorClassifier(self.clip_encoder)

        self.faiss_index = FAISSIndex()
        if self.index_path.exists() and self.metadata_path.exists():
            self.faiss_index.load(str(self.index_path), str(self.metadata_path))
        else:
            logger.warning("FAISS index not found. Build it before processing videos.")

    @property
    def index_path(self) -> Path:
        return Path(self.config["matching"]["faiss_index_path"])

    @property
    def metadata_path(self) -> Path:
        return Path(self.config["matching"]["catalog_metadata_path"])

    def build_index(self, catalog_path: str = None) -> int:
        """Build and save the product index; the current one stays live if this fails"""
        catalog = load_catalog(catalog_path or Path(self.config["paths"]["catalog_dir"]) / "catalog.csv")
        with self._lock:
            index = FAISSIndex()
            index.build_from_catalog(catalog, self.clip_encoder)
            index.save(str(self.index_path), str(self.metadata_path))
            self.faiss_index = index
        return len(index.metadata)

    def _find_items(self, frame):
        """Yield (fashion_type, crop) for each item in a frame"""
        for detection in self.yolo_detector.detect(frame):
            crop = crop_detection(frame, detection["bbox"])
            if detection["class_name"] != "person":
                yield detection["fashion_type"], crop
                continue
            for garment in self.clothing_detector.detect(crop):
                yield garment["fashion_type"], crop_detection(crop, garment["bbox"], expand=False)

    def process(self, video_path: str, video_id: str, caption: str = "", hashtags: str = "") -> dict:
        """Tag one video; caption and hashtags default to the video's .txt file"""
        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        if not self.faiss_index.is_built:
            raise IndexNotBuiltError("FAISS index not built. Build the index first.")
        if not caption and not hashtags:
            caption, hashtags = load_video_metadata(video_path)

        with self._lock:
            matching = self.config["matching"]
            matcher = ProductMatcher(
                faiss_index=self.faiss_index,
                exact_threshold=matching["similarity_thresholds"]["exact_match"],
                similar_threshold=matching["similarity_thresholds"]["similar_match"],
                top_k=matching["top_k"],
            )

            # The same item shows up in many frames, so keep only its most confident sighting
            best = {}
            frame_count = 0
            for frame, _ in self.frame_extractor.iter_frames(video_path):
                frame_count += 1
                for fashion_type, crop in self._find_items(frame):
                    if min(crop.shape[:2]) < MIN_CROP_SIZE:
                        continue
                    embedding = self.clip_encoder.encode_image(crop)
                    matches = [m for m in matcher.match(embedding, fashion_type)
                               if m["match_type"] != "no_match"]
                    if not matches:
                        continue
                    key = (fashion_type, matches[0]["matched_product_id"])
                    if key not in best or matches[0]["confidence"] > best[key]["confidence"]:
                        best[key] = {"type": fashion_type,
                                     "color": self.color_classifier.classify(embedding),
                                     **matches[0], "alternatives": matches[1:]}
            if not frame_count:
                raise ValueError(f"No frames could be read from {video_path}")

            vibes = self.vibe_classifier.classify(caption=caption, hashtags=hashtags)

        products = sorted(best.values(), key=lambda p: p["confidence"], reverse=True)
        logger.info("%s: %d frames, %d products, %d vibes", video_id, frame_count, len(products), len(vibes))
        return {"video_id": video_id, "vibes": [vibe for vibe, _ in vibes], "products": products}
