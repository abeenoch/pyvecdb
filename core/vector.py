import numpy as np
from typing import Literal

DistanceMetric = Literal["cosine", "euclidean", "dot_product"]


class VectorOps:
    """
    Vector operations handler with support for multiple distance metrics.
    
    All methods are optimized for batch operations (comparing one query
    vector against many database vectors).
    """
    
    @staticmethod
    def normalize(vectors: np.ndarray) -> np.ndarray:
        """
        L2 normalize vectors (make them unit length).
        
        Why normalize?
        - For cosine similarity, we can use dot product on normalized vectors
        - Reduces numerical errors
        - Makes some operations faster
        
        Args:
            vectors: Array of shape (n_vectors, dim) or (dim,)
        
        Returns:
            Normalized vectors with same shape
        """
        if vectors.ndim == 1:
            norm = np.linalg.norm(vectors)
            return vectors / norm if norm > 0 else vectors
        
        # For batch of vectors
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1, norms)
        return vectors / norms
    
    @staticmethod
    def cosine_similarity(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between query and multiple vectors.
        
        Cosine similarity = dot(A, B) / (||A|| * ||B||)
        Range: [-1, 1] where 1 = identical direction, -1 = opposite
        
        For search, we typically want HIGHEST similarity (closest to 1).
        
        Args:
            query: Single vector of shape (dim,)
            vectors: Database vectors of shape (n_vectors, dim)
        
        Returns:
            Similarities of shape (n_vectors,)
        """
        # Normalize both query and database vectors
        query_norm = VectorOps.normalize(query)
        vectors_norm = VectorOps.normalize(vectors)
        
        # Dot product of normalized vectors = cosine similarity
        similarities = np.dot(vectors_norm, query_norm)
        return similarities
    
    @staticmethod
    def euclidean_distance(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        """
        Compute Euclidean (L2) distance between query and multiple vectors.
        
        L2 distance = sqrt(sum((A - B)^2))
        Range: [0, ∞) where 0 = identical
        
        For search, we want SMALLEST distance (closest to 0).
        
        Args:
            query: Single vector of shape (dim,)
            vectors: Database vectors of shape (n_vectors, dim)
        
        Returns:
            Distances of shape (n_vectors,)
        """
        # Vectorized: compute difference for all vectors at once
        diff = vectors - query
        # Sum of squares along dimension axis, then sqrt
        distances = np.sqrt(np.sum(diff * diff, axis=1))
        return distances
    
    @staticmethod
    def dot_product(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        """
        Compute dot product between query and multiple vectors.
        
        Dot product = sum(A * B)
        Range: (-∞, ∞)
        
        For search, we typically want HIGHEST dot product.
        Often used when vectors are already normalized.
        
        Args:
            query: Single vector of shape (dim,)
            vectors: Database vectors of shape (n_vectors, dim)
        
        Returns:
            Dot products of shape (n_vectors,)
        """
        return np.dot(vectors, query)
    
    @staticmethod
    def compute_distance(
        query: np.ndarray,
        vectors: np.ndarray,
        metric: DistanceMetric = "cosine"
    ) -> np.ndarray:
        """
        Unified interface for computing distances with any metric.
        
        Args:
            query: Single vector of shape (dim,)
            vectors: Database vectors of shape (n_vectors, dim)
            metric: Which distance metric to use
        
        Returns:
            Distances/similarities of shape (n_vectors,)
        """
        if metric == "cosine":
            return VectorOps.cosine_similarity(query, vectors)
        elif metric == "euclidean":
            return VectorOps.euclidean_distance(query, vectors)
        elif metric == "dot_product":
            return VectorOps.dot_product(query, vectors)
        else:
            raise ValueError(f"Unknown metric: {metric}")
    
    @staticmethod
    def get_top_k(
        scores: np.ndarray,
        k: int,
        metric: DistanceMetric = "cosine"
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Get indices and scores of top-k results.
        
        Important: Different metrics want different things!
        - Cosine & dot_product: HIGHEST values are best
        - Euclidean: LOWEST values are best
        
        Args:
            scores: Array of distances/similarities
            k: Number of top results to return
            metric: Metric used (determines sort order)
        
        Returns:
            (indices, scores) - Top k indices and their scores
        """
        k = min(k, len(scores))
        
        if metric in ["cosine", "dot_product"]:
            # Want highest values - use argpartition then sort
            # argpartition is faster than full sort when k << n
            top_k_idx = np.argpartition(scores, -k)[-k:]
            top_k_idx = top_k_idx[np.argsort(scores[top_k_idx])[::-1]]
        else:  # euclidean
            # Want lowest values
            top_k_idx = np.argpartition(scores, k)[:k]
            top_k_idx = top_k_idx[np.argsort(scores[top_k_idx])]
        
        return top_k_idx, scores[top_k_idx]

