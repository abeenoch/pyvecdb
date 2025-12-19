import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import sys
import os

# Add parent directory to path so we can import core modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.vector import VectorOps, DistanceMetric
from core.storage import VectorStorage, VectorRecord


class FlatIndex:
    """
    Brute-force vector index.
    
    Time Complexity:
    - Insert: O(1)
    - Search: O(n * d) where n=num_vectors, d=dimension
    - Delete: O(1)
    
    Space Complexity: O(n * d)
    
    This is the "native" approach - we compare against everything.
    For small datasets (<10k vectors), this is quite fast!
    """
    
    def __init__(self, dimension: int, metric: DistanceMetric = "cosine"):
        """
        Initialize the flat index.
        
        Args:
            dimension: Vector dimensionality
            metric: Distance metric to use
        """
        self.dimension = dimension
        self.metric = metric
        self.storage = VectorStorage(dimension=dimension)
    
    def insert(
        self, 
        id: Any, 
        vector: np.ndarray, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Insert a vector into the index.
        
        Args:
            id: Unique identifier
            vector: Vector of shape (dimension,)
            metadata: Optional metadata
        """
        self.storage.insert(id=id, vector=vector, metadata=metadata)
    
    def search(
        self, 
        query: np.ndarray, 
        k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[Any, float]]:
        """
        Search for k nearest neighbors.
        
        This is where the "brute-force" happens:
        1. Get all vectors from storage
        2. Compute distance to ALL of them
        3. Return top k
        
        Args:
            query: Query vector of shape (dimension,)
            k: Number of results to return
            filters: Optional metadata filters
        
        Returns:
            List of (id, score) tuples, sorted by best match first
        
        Complexity: O(n * d) where n=vectors, d=dimension
        """
        # Validate query dimension
        query = np.array(query)
        if query.shape != (self.dimension,):
            raise ValueError(
                f"Query dimension {query.shape} doesn't match "
                f"index dimension {self.dimension}"
            )
        
        # Handle empty index
        if len(self.storage) == 0:
            return []
        
        # Get candidates
        if filters:
            candidate_ids = self.storage.filter_by_metadata(filters)
            if not candidate_ids:
                return []
            # Get vectors for filtered IDs
            candidate_vectors = np.array([
                self.storage.get(id).vector for id in candidate_ids
            ])
        else:
            candidate_ids = self.storage.get_all_ids()
            candidate_vectors = self.storage.get_all_vectors()
        
        # THE BRUTE-FORCE STEP.Compute distance to all candidates
        scores = VectorOps.compute_distance(
            query=query,
            vectors=candidate_vectors,
            metric=self.metric
        )
        
        # Get top k
        top_k_indices, top_k_scores = VectorOps.get_top_k(
            scores=scores,
            k=k,
            metric=self.metric
        )
        
        # Map indices back to IDs
        results = [
            (candidate_ids[idx], top_k_scores[i]) 
            for i, idx in enumerate(top_k_indices)
        ]
        
        return results
    
    def delete(self, id: Any) -> bool:
        """
        Delete a vector by ID.
        
        Args:
            id: ID to delete
        
        Returns:
            True if deleted, False if not found
        
        Complexity: O(1)
        """
        return self.storage.delete(id)
    
    def get(self, id: Any) -> Optional[VectorRecord]:
        """
        Retrieve a vector record by ID.
        
        Args:
            id: ID to lookup
        
        Returns:
            VectorRecord if found, None otherwise
        """
        return self.storage.get(id)
    
    def size(self) -> int:
        """Return number of vectors in the index."""
        return len(self.storage)
    
    def __len__(self) -> int:
        return self.size()
    
    def __repr__(self) -> str:
        return (
            f"FlatIndex(dimension={self.dimension}, "
            f"metric={self.metric}, size={self.size()})"
        )
