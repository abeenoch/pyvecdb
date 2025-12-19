import numpy as np
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field


@dataclass
class VectorRecord:
    """
    A single record in our vector database.
    
    Attributes:
        id: Unique identifier (can be string or int)
        vector: The embedding/vector as numpy array
        metadata: Optional metadata (e.g., {"category": "tech", "year": 2024})
    """
    id: Any
    vector: np.ndarray
    metadata: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        """Ensure vector is a numpy array."""
        if not isinstance(self.vector, np.ndarray):
            self.vector = np.array(self.vector)


class VectorStorage:
    """
    
    This class manages:
    - Storing vectors and metadata
    - Fast ID-based lookup
    - Efficient batch operations
    - Dimension validation
    
    Key Design Decision:
    We store vectors in a dict for O(1) lookup, but also maintain
    a separate numpy array for batch distance computations.
    This trades memory for speed.
    """
    
    def __init__(self, dimension: int):
        """
        Initialize storage with a fixed vector dimension.
        
        Args:
            dimension: Expected dimensionality of all vectors
        
        Why fixed dimension?
        - Ensures all vectors can be compared
        - Allows efficient numpy operations
        - Matches real-world embedding models (e.g., OpenAI = 1536)
        """
        self.dimension = dimension
        self._records: Dict[Any, VectorRecord] = {}
        self._id_to_index: Dict[Any, int] = {}  # Maps ID to position in matrix
        self._vector_matrix: Optional[np.ndarray] = None  # Shape: (n, dimension)
        self._needs_rebuild = False
    
    def insert(self, id: Any, vector: np.ndarray, metadata: Optional[Dict] = None) -> None:
        """
        Insert or update a vector.
        
        Args:
            id: Unique identifier
            vector: Vector of shape (dimension,)
            metadata: Optional metadata dictionary
        
        Raises:
            ValueError: If vector dimension doesn't match
        """
        vector = np.array(vector)
        
        # Validate dimension
        if vector.shape != (self.dimension,):
            raise ValueError(
                f"Vector dimension {vector.shape} doesn't match "
                f"storage dimension {self.dimension}"
            )
        
        # Create record
        record = VectorRecord(id=id, vector=vector, metadata=metadata)
        
        # Update or insert
        if id in self._records:
            # Update existing - need to rebuild matrix
            self._records[id] = record
            self._needs_rebuild = True
        else:
            # New insertion
            self._records[id] = record
            self._needs_rebuild = True
    
    def delete(self, id: Any) -> bool:
        """
        Delete a vector by ID.
        
        Args:
            id: ID of vector to delete
        
        Returns:
            True if deleted, False if ID not found
        """
        if id in self._records:
            del self._records[id]
            self._needs_rebuild = True
            return True
        return False
    
    def get(self, id: Any) -> Optional[VectorRecord]:
        """
        Get a vector record by ID.
        
        Args:
            id: ID to lookup
        
        Returns:
            VectorRecord if found, None otherwise
        """
        return self._records.get(id)
    
    def get_all_vectors(self) -> np.ndarray:
        """
        Get all vectors as a matrix for batch operations.
        
        This is the key method for search operations!
        
        Returns:
            Matrix of shape (n_vectors, dimension)
        
        Implementation Note:
        We cache this matrix and only rebuild when needed.
        This is a classic time-memory tradeoff.
        """
        if self._needs_rebuild or self._vector_matrix is None:
            self._rebuild_matrix()
        return self._vector_matrix
    
    def get_all_ids(self) -> List[Any]:
        """
        Get all IDs in the same order as get_all_vectors().
        
        This is crucial for mapping search results back to IDs!
        
        Returns:
            List of IDs in matrix order
        """
        if self._needs_rebuild or self._vector_matrix is None:
            self._rebuild_matrix()
        # Return IDs in the same order as the matrix
        return [id for id, _ in sorted(self._id_to_index.items(), key=lambda x: x[1])]
    
    def _rebuild_matrix(self) -> None:
        """
        Rebuild the vector matrix and ID mappings.
        
        Called automatically when needed.
        Time Complexity: O(n) where n = number of vectors
        """
        if not self._records:
            self._vector_matrix = np.array([]).reshape(0, self.dimension)
            self._id_to_index = {}
            self._needs_rebuild = False
            return
        
        # Get all records in consistent order
        ids = list(self._records.keys())
        vectors = [self._records[id].vector for id in ids]
        
        # Build matrix
        self._vector_matrix = np.vstack(vectors)
        
        # Build ID to index mapping
        self._id_to_index = {id: idx for idx, id in enumerate(ids)}
        
        self._needs_rebuild = False
    
    def size(self) -> int:
        """Return number of vectors stored."""
        return len(self._records)
    
    def filter_by_metadata(self, filters: Dict[str, Any]) -> List[Any]:
        """
        Get IDs of vectors matching metadata filters.
        
        Args:
            filters: Dictionary of metadata key-value pairs to match
                    Example: {"category": "tech", "year": 2024}
        
        Returns:
            List of IDs matching all filters
        
        Note: This is a simple exact-match filter.
        Production systems would support ranges, inequalities, etc.
        """
        matching_ids = []
        
        for id, record in self._records.items():
            if record.metadata is None:
                continue
            
            # Check if all filter conditions match
            if all(record.metadata.get(key) == value for key, value in filters.items()):
                matching_ids.append(id)
        
        return matching_ids
    
    def __len__(self) -> int:
        """Allow len(storage) to work."""
        return self.size()
    
    def __contains__(self, id: Any) -> bool:
        """Allow 'id in storage' to work."""
        return id in self._records
    
    def __repr__(self) -> str:
        return f"VectorStorage(dimension={self.dimension}, size={self.size()})"

