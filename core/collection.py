from __future__ import annotations
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Literal
from dataclasses import dataclass, asdict
import numpy as np

from indices.flat import FlatIndex
from indices.hnsw import HNSWIndex

IndexType = Literal["flat", "hnsw"]
DistanceMetric = Literal["cosine", "euclidean", "dot_product"]


@dataclass
class SearchResult:
    """Result from a search query."""
    id: str
    score: float
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict:
        return asdict(self)


class Collection:
    """
    A collection of vectors with consistent configuration.
    
    Similar to:
    - A "table" in SQL databases
    - An "index" in Elasticsearch
    - A "collection" in MongoDB
    
    Features:
    - Automatic index selection (flat vs HNSW)
    - Metadata filtering
    - Persistence (save/load)
    """
    
    def __init__(
        self,
        name: str,
        dimension: int,
        index_type: IndexType = "hnsw",
        metric: DistanceMetric = "cosine",
        # HNSW parameters
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 100,
        max_elements: int = 1000000
    ):
        """
        Create a new collection.
        
        Args:
            name: Collection name (must be unique in database)
            dimension: Vector dimensionality (all vectors must match)
            index_type: 'flat' (exact) or 'hnsw' (approximate)
            metric: Distance metric
            M: HNSW max connections per node
            ef_construction: HNSW build quality
            ef_search: HNSW search quality
            max_elements: Max vectors (HNSW only)
        """
        self.name = name
        self.dimension = dimension
        self.index_type = index_type
        self.metric = metric
        
        # HNSW config
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.max_elements = max_elements
        
        # Create index
        if index_type == "flat":
            self.index = FlatIndex(dimension=dimension, metric=metric)
        else:  # hnsw
            self.index = HNSWIndex(
                dimension=dimension,
                metric=metric,
                M=M,
                ef_construction=ef_construction,
                ef_search=ef_search,
                max_elements=max_elements
            )
    
    def insert(
        self,
        id: str,
        vector: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Insert a vector into the collection.
        
        Args:
            id: Unique identifier (string)
            vector: Numpy array of shape (dimension,)
            metadata: Optional metadata dictionary
        """
        self.index.insert(id=id, vector=vector, metadata=metadata)
    
    def insert_many(
        self,
        ids: List[str],
        vectors: np.ndarray,
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """
        Batch insert multiple vectors.
        
        Args:
            ids: List of unique identifiers
            vectors: Array of shape (n, dimension)
            metadata: Optional list of metadata dicts
        """
        if len(ids) != len(vectors):
            raise ValueError("Number of IDs must match number of vectors")
        
        if metadata and len(metadata) != len(vectors):
            raise ValueError("Number of metadata items must match number of vectors")
        
        for i, (id, vec) in enumerate(zip(ids, vectors)):
            meta = metadata[i] if metadata else None
            self.insert(id, vec, meta)
    
    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        ef: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Search for k nearest neighbors.
        
        Args:
            query: Query vector of shape (dimension,)
            k: Number of results
            ef: HNSW search quality (higher = better recall but slower)
            filters: Metadata filters (exact match)
                Example: {"category": "tech", "year": 2024}
        
        Returns:
            List of SearchResult objects
        """
        # Search index
        if hasattr(self.index, 'search'):
            if self.index_type == "hnsw" and ef is not None:
                results = self.index.search(query, k=k, ef=ef, filters=filters)
            else:
                results = self.index.search(query, k=k, filters=filters)
        else:
            raise AttributeError(f"Index type {self.index_type} doesn't support search")
        
        # Convert to SearchResult objects
        search_results = []
        for id, score in results:
            metadata = self.index.get_metadata(id) if hasattr(self.index, 'get_metadata') else None
            search_results.append(SearchResult(
                id=id,
                score=score,
                metadata=metadata
            ))
        
        return search_results
    
    def delete(self, id: str) -> bool:
        """
        Delete a vector by ID.
        
        Args:
            id: Vector ID
        
        Returns:
            True if deleted, False if not found
        """
        return self.index.delete(id)
    
    def get(self, id: str) -> Optional[Dict[str, Any]]:
        """
        Get a vector and its metadata by ID.
        
        Args:
            id: Vector ID
        
        Returns:
            Dict with 'vector' and 'metadata' or None if not found
        """
        if hasattr(self.index, 'get_vector'):
            vector = self.index.get_vector(id)
            metadata = self.index.get_metadata(id) if hasattr(self.index, 'get_metadata') else None
            
            if vector is not None:
                return {
                    "id": id,
                    "vector": vector,
                    "metadata": metadata
                }
        
        return None
    
    def size(self) -> int:
        """Return number of vectors in collection."""
        return len(self.index)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        stats = {
            "name": self.name,
            "dimension": self.dimension,
            "index_type": self.index_type,
            "metric": self.metric,
            "size": self.size()
        }
        
        # Add HNSW-specific stats
        if self.index_type == "hnsw" and hasattr(self.index, 'get_stats'):
            stats.update(self.index.get_stats())
        
        return stats
    
    def save(self, path: Path) -> None:
        """
        Save collection to disk.
        
        Args:
            path: Directory path to save to
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save configuration
        config = {
            "name": self.name,
            "dimension": self.dimension,
            "index_type": self.index_type,
            "metric": self.metric,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "max_elements": self.max_elements
        }
        
        with open(path / "config.json", "w") as f:
            json.dump(config, f, indent=2)
        
        # Save index
        if self.index_type == "hnsw" and hasattr(self.index, 'save_index'):
            self.index.save_index(str(path / "hnsw_index.bin"))
        
        # Save storage (metadata + vectors)
        with open(path / "storage.pkl", "wb") as f:
            pickle.dump({
                "storage": self.index.storage,
                "id_to_idx": getattr(self.index, '_id_to_idx', {}),
                "idx_to_id": getattr(self.index, '_idx_to_id', {}),
                "next_idx": getattr(self.index, '_next_idx', 0)
            }, f)
    
    @classmethod
    def load(cls, path: Path) -> Collection:
        """
        Load collection from disk.
        
        Args:
            path: Directory path to load from
        
        Returns:
            Loaded Collection
        """
        path = Path(path)
        
        # Load configuration
        with open(path / "config.json", "r") as f:
            config = json.load(f)
        
        # Create collection
        collection = cls(
            name=config["name"],
            dimension=config["dimension"],
            index_type=config["index_type"],
            metric=config["metric"],
            M=config.get("M", 16),
            ef_construction=config.get("ef_construction", 200),
            ef_search=config.get("ef_search", 100),
            max_elements=config.get("max_elements", 1000000)
        )
        
        # Load storage
        with open(path / "storage.pkl", "rb") as f:
            data = pickle.load(f)
        
        collection.index.storage = data["storage"]
        
        if hasattr(collection.index, '_id_to_idx'):
            collection.index._id_to_idx = data.get("id_to_idx", {})
            collection.index._idx_to_id = data.get("idx_to_id", {})
            collection.index._next_idx = data.get("next_idx", 0)
        
        # Load HNSW index
        if collection.index_type == "hnsw" and hasattr(collection.index, 'load_index'):
            index_path = path / "hnsw_index.bin"
            if index_path.exists():
                collection.index.load_index(str(index_path))
        
        return collection
    
    def __repr__(self) -> str:
        return (
            f"Collection(name='{self.name}', index_type='{self.index_type}', "
            f"metric='{self.metric}', size={self.size()})"
        )

