"""Product matching logic with similarity thresholds"""

from typing import Dict, List
from .faiss_index import FAISSIndex
import numpy as np


# Detectors often confuse these two, so either may match the other
UPPER_BODY = {"top", "jacket"}


class ProductMatcher:
    """Match detected fashion items to catalog products"""
    
    def __init__(self,
                 faiss_index: FAISSIndex,
                 exact_threshold: float = 0.9,
                 similar_threshold: float = 0.75,
                 top_k: int = 5):
        """
        Initialize product matcher
        
        Args:
            faiss_index: FAISSIndex instance
            exact_threshold: Similarity threshold for exact match (default: 0.9)
            similar_threshold: Similarity threshold for similar match (default: 0.75)
            top_k: Number of top matches to retrieve (default: 5)
        """
        self.faiss_index = faiss_index
        self.exact_threshold = exact_threshold
        self.similar_threshold = similar_threshold
        self.top_k = top_k
    
    def match(self, query_embedding: np.ndarray, fashion_type: str = None) -> List[Dict]:
        """
        Match a cropped detection to catalog products
        
        Args:
            query_embedding: CLIP embedding of the cropped item
            fashion_type: Only match catalog products of this type, if the catalog has categories
        
        Returns:
            List of match dictionaries with:
            - matched_product_id: Product ID
            - confidence: Similarity score
            - match_type: "exact", "similar", or "no_match"
            - product_name: Product name (optional)
        """
        # Search for similar products
        categories = UPPER_BODY if fashion_type in UPPER_BODY else {fashion_type} if fashion_type else None
        results = self.faiss_index.search(query_embedding, top_k=self.top_k, categories=categories)
        
        matches = []
        for metadata, similarity in results:
            # Classify match type
            if similarity >= self.exact_threshold:
                match_type = "exact"
            elif similarity >= self.similar_threshold:
                match_type = "similar"
            else:
                match_type = "no_match"
            
            match = {
                "matched_product_id": metadata.get("product_id", ""),
                "confidence": min(float(similarity), 1.0),  # rounding can exceed 1,
                "match_type": match_type,
                "product_name": metadata.get("product_name", ""),
            }
            
            matches.append(match)
        
        return matches
