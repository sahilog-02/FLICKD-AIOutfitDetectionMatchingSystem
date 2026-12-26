"""FAISS index builder and searcher for product matching"""

import faiss
import numpy as np
import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Set, Tuple
import pandas as pd


class FAISSIndex:
    """FAISS index for fast similarity search"""
    
    def __init__(self, embedding_dim: int = 512):
        """
        Initialize FAISS index
        
        Args:
            embedding_dim: Dimension of embeddings (512 for ViT-B-32)
        """
        self.embedding_dim = embedding_dim
        self.index = None
        self.metadata = []  # Store product metadata (id, name, url, etc.)
        self.is_built = False
    
    def build_index(self, embeddings: np.ndarray, metadata: List[dict]):
        """
        Build FAISS index from embeddings
        
        Args:
            embeddings: Array of normalized embeddings (N x embedding_dim)
            metadata: List of product metadata dicts with keys:
                - product_id: Unique product identifier
                - product_name: Product name
                - image_url: Image URL
                - (optional) other fields
        """
        if len(embeddings) != len(metadata):
            raise ValueError("Number of embeddings must match number of metadata entries")
        
        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(f"Embedding dimension mismatch: expected {self.embedding_dim}, got {embeddings.shape[1]}")
        
        # Normalize embeddings (should already be normalized, but ensure)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)
        
        # Create FAISS index (IndexFlatIP for inner product = cosine similarity for normalized vectors)
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        
        # Convert to float32 for FAISS
        embeddings_f32 = embeddings.astype(np.float32)
        
        # Add embeddings to index
        self.index.add(embeddings_f32)
        
        # Store metadata
        self.metadata = metadata
        self.is_built = True
        
        print(f"Built FAISS index with {len(embeddings)} products")
    
    def build_from_catalog(self, catalog_df: pd.DataFrame, encoder, batch_size: int = 32):
        """
        Build index from catalog DataFrame, using the first image of each product
        
        Args:
            catalog_df: DataFrame with columns: product_id, image_url (URL or local path),
                and optionally product_name and category
            encoder: CLIPEncoder instance for encoding images
            batch_size: Batch size for encoding
        """
        catalog_df = catalog_df[catalog_df['image_url'] != ''].drop_duplicates('product_id')
        products = catalog_df.to_dict('records')
        print(f"Encoding {len(products)} catalog images...")
        
        def load(product):
            try:
                return encoder.load_image(product['image_url'])
            except Exception as e:
                print(f"Warning: Skipping product {product['product_id']}: {e}")
                return None
        
        embeddings_list = []
        metadata_list = []
        with ThreadPoolExecutor(16) as pool:
            for i in range(0, len(products), batch_size):
                batch = products[i:i + batch_size]
                loaded = [(p, image) for p, image in zip(batch, pool.map(load, batch)) if image]
                if loaded:
                    embeddings_list.append(encoder.encode_images_batch([image for _, image in loaded]))
                    metadata_list.extend({
                        'product_id': str(p['product_id']),
                        'product_name': p.get('product_name') or f"Product {p['product_id']}",
                        'image_url': p['image_url'],
                        'category': (p.get('category') or '').strip().lower(),
                    } for p, _ in loaded)
                print(f"Processed {min(i + batch_size, len(products))} / {len(products)} products")
        
        if not embeddings_list:
            raise ValueError("No catalog images could be loaded")
        
        self.build_index(np.vstack(embeddings_list), metadata_list)
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5,
               categories: Optional[Set[str]] = None) -> List[Tuple[dict, float]]:
        """
        Search for similar products
        
        Args:
            query_embedding: Query embedding vector (normalized)
            top_k: Number of top results to return
            categories: Only return products in these categories, or with none set
        
        Returns:
            List of (metadata_dict, similarity_score) tuples, sorted by similarity
        """
        if not self.is_built:
            raise ValueError("Index not built. Call build_index() first.")
        
        # Normalize query embedding
        query_embedding = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        
        # Reshape to (1, embedding_dim)
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        
        # Search
        params = None
        if categories:
            allowed = [i for i, m in enumerate(self.metadata)
                       if not m.get('category') or m['category'] in categories]
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(allowed))
        similarities, indices = self.index.search(query_embedding, top_k, params=params)
        
        # Get results
        results = []
        for idx, sim in zip(indices[0], similarities[0]):
            if idx >= 0:  # FAISS pads missing results with -1
                results.append((self.metadata[idx], float(sim)))
        
        return results
    
    def save(self, index_path: str, metadata_path: str):
        """
        Save index and metadata to disk
        
        Args:
            index_path: Path to save FAISS index
            metadata_path: Path to save metadata JSON
        """
        if not self.is_built:
            raise ValueError("Index not built. Cannot save.")
        
        # Save FAISS index
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f)
        
        print(f"Saved index to {index_path} and metadata to {metadata_path}")
    
    def load(self, index_path: str, metadata_path: str):
        """
        Load index and metadata from disk
        
        Args:
            index_path: Path to FAISS index file
            metadata_path: Path to metadata JSON file
        """
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        self.embedding_dim = self.index.d
        
        # Load metadata
        with open(metadata_path, encoding='utf-8') as f:
            self.metadata = json.load(f)
        
        self.is_built = True
        print(f"Loaded index with {len(self.metadata)} products from {index_path}")


