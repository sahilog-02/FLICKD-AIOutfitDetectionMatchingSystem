"""CLIP zero-shot color naming"""

import numpy as np

COLORS = [
    "black", "white", "red", "blue", "green", "yellow", "orange", "pink",
    "purple", "brown", "gray", "beige", "navy", "maroon", "teal",
]


class ColorClassifier:
    """Names an item's color from its CLIP embedding, so the background matters little"""

    def __init__(self, clip_encoder):
        self.color_embeddings = np.array([clip_encoder.encode_text(color) for color in COLORS])

    def classify(self, image_embedding: np.ndarray) -> str:
        """Return the color name closest to an item's image embedding"""
        return COLORS[int(np.argmax(self.color_embeddings @ image_embedding))]
