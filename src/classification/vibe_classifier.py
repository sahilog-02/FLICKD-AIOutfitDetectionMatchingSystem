"""CLIP-Text zero-shot vibe classification"""

import numpy as np
from typing import List, Tuple, Dict
from .vibe_taxonomy import VIBE_TAXONOMY, get_vibe_keywords
from ..matching.clip_encoder import CLIPEncoder


# CLIP scores any two sentences as fairly similar, so scores are measured relative to these
NEUTRAL_TEXTS = [
    "a video", "hello", "random text", "a recipe for dinner", "sports news",
    "a software tutorial", "a photo of an animal", "office paperwork",
]

# Without these, any caption about clothes scores high on every vibe
NEUTRAL_FASHION_TEXTS = [
    "my outfit today", "outfit of the day", "what I wore this week", "new clothes haul",
    "a photo of a person wearing clothes", "fashion and style", "trying on clothes",
]


class VibeClassifier:
    """Zero-shot vibe classifier using CLIP-Text"""
    
    def __init__(self, clip_encoder: CLIPEncoder, top_k: int = 3,
                 min_confidence: float = 0.27, max_gap: float = 0.05):
        """
        Initialize vibe classifier
        
        Args:
            clip_encoder: CLIPEncoder instance (shared with image encoder)
            top_k: Number of top vibes to return (default: 3)
            min_confidence: Minimum similarity above neutral text (default: 0.27)
            max_gap: Largest distance from the top vibe's score (default: 0.05)
        """
        self.clip_encoder = clip_encoder
        self.top_k = top_k
        self.min_confidence = min_confidence
        self.max_gap = max_gap
        self.vibe_taxonomy = VIBE_TAXONOMY
        self.vibe_keywords = get_vibe_keywords()
        
        self.neutral_embedding = np.mean([
            np.mean([clip_encoder.encode_text(t) for t in texts], axis=0)
            for texts in (NEUTRAL_TEXTS, NEUTRAL_FASHION_TEXTS)
        ], axis=0)
        
        # Pre-encode vibes for efficiency
        self.vibe_embeddings = self._encode_vibes()
    
    def _encode(self, text: str) -> np.ndarray:
        """Encode text as a unit vector pointing away from neutral text"""
        embedding = self.clip_encoder.encode_text(text) - self.neutral_embedding
        return embedding / (np.linalg.norm(embedding) + 1e-8)
    
    def _encode_vibes(self) -> Dict[str, np.ndarray]:
        """
        Pre-encode the keywords of every vibe
        
        Returns:
            Dictionary mapping vibe names to embeddings
        """
        return {vibe: self._encode(", ".join(self.vibe_keywords[vibe])) for vibe in self.vibe_taxonomy}
    
    def classify(self, caption: str = "", hashtags: str = "") -> List[Tuple[str, float]]:
        """
        Classify vibe from caption and hashtags
        
        Args:
            caption: Video caption text
            hashtags: Hashtags string (e.g., "#coquette #summer")
        
        Returns:
            List of (vibe_name, confidence_score) tuples, sorted by confidence
        """
        # Combine caption and hashtags
        text_input = f"{caption} {hashtags}".strip()
        
        if not text_input:
            return []
        
        # Encode input text
        text_embedding = self._encode(text_input)
        
        # Compute cosine similarity with all vibe embeddings
        similarities = []
        for vibe, vibe_embedding in self.vibe_embeddings.items():
            # Cosine similarity (dot product for normalized vectors)
            similarity = np.dot(text_embedding, vibe_embedding)
            similarities.append((vibe, float(similarity)))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Keep confident vibes that are close to the best one, and return top-k
        cutoff = max(self.min_confidence, similarities[0][1] - self.max_gap)
        filtered = [(vibe, conf) for vibe, conf in similarities if conf >= cutoff]
        
        return filtered[:self.top_k]
    
    def classify_batch(self, texts: List[str]) -> List[List[Tuple[str, float]]]:
        """
        Classify vibes for multiple text inputs
        
        Args:
            texts: List of text inputs (caption + hashtags)
        
        Returns:
            List of classification results, one per input
        """
        results = []
        for text in texts:
            # Split text into caption and hashtags (simple heuristic)
            parts = text.split()
            hashtags = " ".join([p for p in parts if p.startswith("#")])
            caption = " ".join([p for p in parts if not p.startswith("#")])
            
            result = self.classify(caption, hashtags)
            results.append(result)
        
        return results


