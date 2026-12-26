"""Fakes that let the whole pipeline run in seconds without downloading models"""

import cv2
import numpy as np
import pytest
from PIL import Image

import src.pipeline as pipeline_module
from src.config import load_config


class FakeEncoder:
    """Embeds an image as its mean color, and text as a fixed vector"""

    def __init__(self, **kwargs):
        pass

    @staticmethod
    def load_image(source):
        with Image.open(source) as image:
            return image.convert("RGB")

    def encode_image(self, image):
        if isinstance(image, np.ndarray):
            image = image[:, :, ::-1]
        embedding = np.zeros(512, dtype=np.float32)
        embedding[:3] = np.asarray(image, dtype=np.float32).mean(axis=(0, 1)) + 1
        return embedding / np.linalg.norm(embedding)

    def encode_images_batch(self, images):
        return np.array([self.encode_image(image) for image in images])

    def encode_text(self, text):
        embedding = np.zeros(512, dtype=np.float32)
        embedding[sum(text.lower().encode()) % 512] = 1
        return embedding


class FakeYOLO:
    """Reports one person filling every frame"""

    def __init__(self, **kwargs):
        pass

    def detect(self, frame, frame_number=0):
        height, width = frame.shape[:2]
        return [{"class_name": "person", "fashion_type": "person", "bbox": (0, 0, width, height)}]


class FakeClothing:
    def __init__(self, **kwargs):
        pass

    def detect(self, image):
        height, width = image.shape[:2]
        return [{"fashion_type": "top", "bbox": (0, 0, width, height), "confidence": 0.9}]


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_module, "CLIPEncoder", FakeEncoder)
    monkeypatch.setattr(pipeline_module, "YOLODetector", FakeYOLO)
    monkeypatch.setattr(pipeline_module, "ClothingDetector", FakeClothing)
    config = load_config()
    config["matching"]["faiss_index_path"] = str(tmp_path / "models" / "index.bin")
    config["matching"]["catalog_metadata_path"] = str(tmp_path / "models" / "metadata.json")
    return pipeline_module.Pipeline(config)


@pytest.fixture
def catalog(tmp_path):
    """Red top, blue top, red bag; the red top has no name"""
    for name, color in [("red", (255, 0, 0)), ("blue", (0, 0, 255))]:
        Image.new("RGB", (32, 32), color).save(tmp_path / f"{name}.png")
    path = tmp_path / "catalog.csv"
    path.write_text(
        "product_id,product_name,image_url,category\n"
        "007,,red.png,top\n"
        "2,Blue top,blue.png,top\n"
        "3,Red bag,red.png,bag\n"
        "4,Broken,missing.png,top\n", encoding="utf-8")
    return str(path)


@pytest.fixture
def make_video(tmp_path):
    def make(name="video.mp4", fps=10, colors=((0, 0, 255),) * 30):
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 64))
        for color in colors:
            writer.write(np.full((64, 64, 3), color, np.uint8))
        writer.release()
        return str(path)
    return make
