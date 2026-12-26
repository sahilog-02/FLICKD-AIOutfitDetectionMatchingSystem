"""Garment detection inside a person crop"""

from typing import Dict, List

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection


class ClothingDetector:
    """Conditional DETR fine-tuned on fashion datasets"""

    LABEL_TO_FASHION_TYPE = {"outer": "jacket"}  # every other label is used as is

    def __init__(self, model_name: str, revision: str, confidence_threshold: float = 0.5,
                 image_size: int = 448, device: str = None):
        """
        Args:
            model_name: Hugging Face model ID
            revision: Pinned model commit
            confidence_threshold: Minimum confidence for detections
            image_size: Shortest side of the model input; larger is slower
            device: 'cuda' or 'cpu', auto-detected if None
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.confidence_threshold = confidence_threshold
        self.processor = AutoImageProcessor.from_pretrained(
            model_name, revision=revision,
            size={"shortest_edge": image_size, "longest_edge": int(image_size * 5 / 3)},
        )
        self.model = AutoModelForObjectDetection.from_pretrained(model_name, revision=revision)
        self.model.to(self.device).eval()

    def detect(self, image: np.ndarray) -> List[Dict]:
        """Detect garments in a BGR image; each has fashion_type, bbox (x, y, w, h), confidence"""
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        result = self.processor.post_process_object_detection(
            outputs, threshold=self.confidence_threshold, target_sizes=[image.shape[:2]])[0]

        detections = []
        for score, label, box in zip(result["scores"], result["labels"], result["boxes"]):
            x1, y1, x2, y2 = box.tolist()
            name = self.model.config.id2label[label.item()]
            detections.append({
                "fashion_type": self.LABEL_TO_FASHION_TYPE.get(name, name),
                "bbox": (x1, y1, x2 - x1, y2 - y1),
                "confidence": score.item(),
            })
        return detections
