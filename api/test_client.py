import requests
import numpy as np
from typing import List, Dict, Any
import time
import os

BASE_URL = "http://localhost:8000"


class PyVecDBClient:
    """Simple Python client for PyVecDB API."""
    
    def __init__(self, base_url: str = BASE_URL):
        self.base_url = base_url
    
    def health_check(self) -> Dict:
        """Check if server is healthy."""
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def create_collection(
        self,
        name: str,
        dimension: int,
        index_type: str = "hnsw",
        metric: str = "cosine",
        **kwargs
    ) -> Dict:
        """Create a new collection."""
        payload = {
            "name": name,
            "dimension": dimension,
            "index_type": index_type,
            "metric": metric,
            **kwargs
        }
        response = requests.post(f"{self.base_url}/collections", json=payload)
        response.raise_for_status()
        return response.json()
    
    def list_collections(self) -> Dict:
        """List all collections."""
        response = requests.get(f"{self.base_url}/collections")
        response.raise_for_status()
        return response.json()
    
    def get_collection(self, name: str) -> Dict:
        """Get collection info."""
        response = requests.get(f"{self.base_url}/collections/{name}")
        response.raise_for_status()
        return response.json()
    
    def delete_collection(self, name: str) -> Dict:
        """Delete a collection."""
        response = requests.delete(f"{self.base_url}/collections/{name}")
        response.raise_for_status()
        return response.json()
    
    def insert(
        self,
        collection: str,
        id: str,
        vector: List[float],
        metadata: Dict[str, Any] = None
    ) -> Dict:
        """Insert a single vector."""
        payload = {
            "id": id,
            "vector": vector,
            "metadata": metadata
        }
        response = requests.post(
            f"{self.base_url}/collections/{collection}/insert",
            json=payload
        )
        response.raise_for_status()
        return response.json()
    
    def insert_batch(
        self,
        collection: str,
        vectors: List[Dict]
    ) -> Dict:
        """Batch insert vectors."""
        payload = {"vectors": vectors}
        response = requests.post(
            f"{self.base_url}/collections/{collection}/insert_batch",
            json=payload
        )
        response.raise_for_status()
        return response.json()
    
    def search(
        self,
        collection: str,
        vector: List[float],
        k: int = 10,
        ef: int = None,
        filters: Dict = None
    ) -> Dict:
        """Search for similar vectors."""
        payload = {
            "vector": vector,
            "k": k
        }
        if ef is not None:
            payload["ef"] = ef
        if filters is not None:
            payload["filters"] = filters
        
        response = requests.post(
            f"{self.base_url}/collections/{collection}/search",
            json=payload
        )
        response.raise_for_status()
        return response.json()
    
    def get_vector(self, collection: str, id: str) -> Dict:
        """Get a vector by ID."""
        response = requests.get(
            f"{self.base_url}/collections/{collection}/vectors/{id}"
        )
        response.raise_for_status()
        return response.json()
    
    def delete_vector(self, collection: str, id: str) -> Dict:
        """Delete a vector."""
        response = requests.delete(
            f"{self.base_url}/collections/{collection}/vectors/{id}"
        )
        response.raise_for_status()
        return response.json()
    
    def save_collection(self, name: str) -> Dict:
        """Save collection to disk."""
        response = requests.post(f"{self.base_url}/collections/{name}/save")
        response.raise_for_status()
        return response.json()
    
    def load_collection(self, name: str) -> Dict:
        """Load collection from disk."""
        response = requests.post(f"{self.base_url}/collections/{name}/load")
        response.raise_for_status()
        return response.json()
    
    def get_stats(self, name: str) -> Dict:
        """Get collection statistics."""
        response = requests.get(f"{self.base_url}/collections/{name}/stats")
        response.raise_for_status()
        return response.json()

    def upload_document(
        self, 
        collection: str, 
        file_path: str,
        chunk_size: int = 500,
        chunk_overlap: int = 50
    ) -> Dict:
        """Upload a document."""
        filename = os.path.basename(file_path)
        with open(file_path, "rb") as f:
            files = {"file": (filename, f)}
            params = {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap}
            response = requests.post(
                f"{self.base_url}/collections/{collection}/upload",
                files=files,
                params=params
            )
        response.raise_for_status()
        return response.json()
        
    def search_text(
        self,
        collection: str,
        text: str,
        k: int = 10,
        ef: int = None,
        filters: Dict = None
    ) -> Dict:
        """Search using text query."""
        payload = {
            "text": text,
            "k": k
        }
        if ef is not None:
            payload["ef"] = ef
        if filters is not None:
            payload["filters"] = filters
            
        response = requests.post(
            f"{self.base_url}/collections/{collection}/search_text",
            json=payload
        )
        response.raise_for_status()
        return response.json()


def demo():
    """Demonstrate API usage."""
    print("="*60)
    print("PyVecDB API Demo")
    print("="*60)
    
    client = PyVecDBClient()
    
    print("\n1. Health Check")
    print("-" * 40)
    health = client.health_check()
    print(f"Status: {health['status']}")
    
    print("\n2. Create Collection")
    print("-" * 40)
    # We use 384 dimensions for document embeddings
    result = client.create_collection(
        name="demo_docs",
        dimension=384,
        index_type="hnsw",
        metric="cosine",
        M=16,
        ef_construction=200
    )
    print(f"✓ {result['message']}")
    
    print("\n3. Insert Vectors")
    print("-" * 40)
    np.random.seed(42)
    
    vector = np.random.randn(384).tolist()
    result = client.insert(
        collection="demo_docs",
        id="doc_0",
        vector=vector,
        metadata={"title": "First Document", "category": "tech"}
    )
    print(f"✓ Inserted single vector: {result['id']}")
    
    
    print("\n4. Document Upload Test")
    print("-" * 40)
    test_file = "test_document.txt"
    with open(test_file, "w") as f:
        f.write("PyVecDB is a high-performance vector database. ")
        f.write("It supports HNSW indexing for fast similarity search. ")
        f.write("This is a test document for the upload feature.")
    
    try:
        result = client.upload_document("demo_docs", test_file, chunk_size=50, chunk_overlap=10)
        print(f"✓ {result['message']}")
        print(f"  Inserted chunks: {result['inserted_chunks']}")
        
        
        print("\n5. Search Vectors using Text")
        print("-" * 40)
        search_result = client.search_text(
            collection="demo_docs",
            text="What is PyVecDB?",
            k=3
        )
        print(f"Query: 'What is PyVecDB?'")
        print(f"Found {len(search_result['results'])} results:")
        for i, r in enumerate(search_result['results'], 1):
            print(f"  {i}. {r['id']}: score={r['score']:.4f}")
            print(f"     Text: {r['metadata'].get('text', 'N/A')}")
    finally:
        if os.path.exists(test_file):
            os.remove(test_file)
    
    
    print("\n6. Collection Statistics")
    print("-" * 40)
    stats = client.get_stats("demo_docs")
    for key, value in stats['statistics'].items():
        print(f"  {key}: {value}")
    

    print("\n7. Save Collection")
    print("-" * 40)
    result = client.save_collection("demo_docs")
    print(f"✓ {result['message']}")
    print(f"  Path: {result['path']}")
    
    print("\nDemo completed successfully! ")
    


if __name__ == "__main__":
    try:
        demo()
    except requests.exceptions.ConnectionError:
        print("\nError: Could not connect to PyVecDB API")
    except Exception as e:
        print(f"\nError: {e}")