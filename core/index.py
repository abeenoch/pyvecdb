from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Any
import numpy as np


class BaseIndex(ABC):    
    def __init__(self, dimension: int, metric: str = "euclidean"):
        """
        Initialize the index.
        
        Args:
            dimension: Dimensionality of vectors
            metric: Distance metric to use (euclidean, cosine, manhattan, dot)
        """
        self.dimension = dimension
        self.metric = metric
        self._validate_metric()
    
    def _validate_metric(self) -> None:
        """Validate that the metric is supported."""
        valid_metrics = ["euclidean", "cosine", "manhattan", "dot"]
        if self.metric not in valid_metrics:
            raise ValueError(f"Metric '{self.metric}' not supported. Choose from {valid_metrics}")
    
    @abstractmethod
    def add(self, vector: np.ndarray, vector_id: str, metadata: Dict[str, Any] = None) -> None:
        """
        Add a vector to the index.
        
        Args:
            vector: Vector to add
            vector_id: Unique identifier for the vector
            metadata: Optional metadata associated with the vector
        """
        pass
    
    @abstractmethod
    def add_batch(self, vectors: np.ndarray, vector_ids: List[str], 
                  metadata: List[Dict[str, Any]] = None) -> None:
        """
        Add multiple vectors to the index.
        
        Args:
            vectors: Array of vectors (shape: [n, dimension])
            vector_ids: List of unique identifiers
            metadata: Optional list of metadata dictionaries
        """
        pass
    
    @abstractmethod
    def search(self, query: np.ndarray, k: int = 10) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Search for k nearest neighbors.
        
        Args:
            query: Query vector
            k: Number of nearest neighbors to return
            
        Returns:
            List of tuples (vector_id, distance, metadata) sorted by distance
        """
        pass
    
    @abstractmethod
    def delete(self, vector_id: str) -> bool:
        """
        Delete a vector from the index.
        
        Args:
            vector_id: Vector identifier
            
        Returns:
            True if deleted, False if not found
        """
        pass
    
    @abstractmethod
    def size(self) -> int:
        """
        Get the number of vectors in the index.
        
        Returns:
            Number of indexed vectors
        """
        pass
    
    @abstractmethod
    def clear(self) -> None:
        """Clear all vectors from the index."""
        pass
