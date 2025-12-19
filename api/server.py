from fastapi import FastAPI, HTTPException, Body, Query, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Dict, Optional, Any, Literal
import numpy as np
from pathlib import Path
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.collection import Collection, SearchResult, IndexType, DistanceMetric
from core.document import DocumentProcessor

# Initialize FastAPI app
app = FastAPI(
    title="PyVecDB",
    description="A python vector database with HNSW indexing",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage for collections
# In production, you'd want persistent storage
collections: Dict[str, Collection] = {}
STORAGE_PATH = Path("./vecdb_storage")
STORAGE_PATH.mkdir(exist_ok=True)

# Initialize document processor 
doc_processor = DocumentProcessor()



class CreateCollectionRequest(BaseModel):
    """Request model for creating a collection."""
    name: str = Field(..., description="Collection name (must be unique)")
    dimension: int = Field(..., gt=0, description="Vector dimensionality")
    index_type: IndexType = Field("hnsw", description="Index type: 'flat' or 'hnsw'")
    metric: DistanceMetric = Field("cosine", description="Distance metric")
    M: int = Field(16, gt=0, description="HNSW: Max connections per node")
    ef_construction: int = Field(200, gt=0, description="HNSW: Build quality")
    ef_search: int = Field(100, gt=0, description="HNSW: Search quality")
    max_elements: int = Field(1000000, gt=0, description="HNSW: Max vectors")
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "documents",
                "dimension": 384,
                "index_type": "hnsw",
                "metric": "cosine",
                "M": 16,
                "ef_construction": 200,
                "ef_search": 100
            }
        }
    )


class InsertRequest(BaseModel):
    """Request model for inserting a single vector."""
    id: str = Field(..., description="Unique vector ID")
    vector: List[float] = Field(..., description="Vector values")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Optional metadata")
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "doc_123",
                "vector": [0.1, 0.2, 0.3],
                "metadata": {"title": "Example Document", "category": "tech"}
            }
        }
    )


class BatchInsertRequest(BaseModel):
    """Request model for batch inserting vectors."""
    vectors: List[InsertRequest] = Field(..., description="List of vectors to insert")
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "vectors": [
                    {
                        "id": "doc_1",
                        "vector": [0.1, 0.2, 0.3],
                        "metadata": {"title": "Doc 1"}
                    },
                    {
                        "id": "doc_2",
                        "vector": [0.4, 0.5, 0.6],
                        "metadata": {"title": "Doc 2"}
                    }
                ]
            }
        }
    )


class SearchRequest(BaseModel):
    """Request model for vector search."""
    vector: List[float] = Field(..., description="Query vector")
    k: int = Field(10, gt=0, le=1000, description="Number of results")
    ef: Optional[int] = Field(None, description="HNSW: Search quality override")
    filters: Optional[Dict[str, Any]] = Field(None, description="Metadata filters")
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "vector": [0.1, 0.2, 0.3],
                "k": 10,
                "ef": 200,
                "filters": {"category": "tech"}
            }
        }
    )


class SearchTextRequest(BaseModel):
    """Request model for text-based search."""
    text: str = Field(..., description="Query text")
    k: int = Field(10, gt=0, le=1000, description="Number of results")
    ef: Optional[int] = Field(None, description="HNSW: Search quality override")
    filters: Optional[Dict[str, Any]] = Field(None, description="Metadata filters")
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "What is PyVecDB?",
                "k": 5,
                "filters": {"source": "manual.pdf"}
            }
        }
    )


class SearchResponse(BaseModel):
    """Response model for search results."""
    results: List[Dict[str, Any]]
    query_time_ms: float


class CollectionInfo(BaseModel):
    """Collection information."""
    name: str
    dimension: int
    index_type: str
    metric: str
    size: int



def get_collection(name: str) -> Collection:
    """Get collection or raise 404."""
    if name not in collections:
        raise HTTPException(status_code=404, detail=f"Collection '{name}' not found")
    return collections[name]



@app.get("/", tags=["Health"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "PyVecDB",
        "version": "1.0.0",
        "status": "running",
        "collections": len(collections),
        "docs": "/docs"
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "collections": len(collections)
    }



@app.post("/collections", status_code=201, tags=["Collections"])
async def create_collection(request: CreateCollectionRequest):
    """
    Create a new vector collection.
    
    A collection is like a table in SQL - it holds vectors with consistent dimensionality.
    """
    if request.name in collections:
        raise HTTPException(
            status_code=400,
            detail=f"Collection '{request.name}' already exists"
        )
    
    try:
        collection = Collection(
            name=request.name,
            dimension=request.dimension,
            index_type=request.index_type,
            metric=request.metric,
            M=request.M,
            ef_construction=request.ef_construction,
            ef_search=request.ef_search,
            max_elements=request.max_elements
        )
        
        collections[request.name] = collection
        
        return {
            "message": f"Collection '{request.name}' created successfully",
            "collection": {
                "name": collection.name,
                "dimension": collection.dimension,
                "index_type": collection.index_type,
                "metric": collection.metric,
                "size": 0
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/collections", tags=["Collections"])
async def list_collections():
    """List all collections."""
    collection_list = []
    for name, collection in collections.items():
        collection_list.append({
            "name": name,
            "dimension": collection.dimension,
            "index_type": collection.index_type,
            "metric": collection.metric,
            "size": collection.size()
        })
    
    return {
        "collections": collection_list,
        "total": len(collection_list)
    }


@app.get("/collections/{name}", tags=["Collections"])
async def get_collection_info(name: str):
    """Get detailed information about a collection."""
    collection = get_collection(name)
    stats = collection.get_stats()
    
    return {
        "collection": stats
    }


@app.delete("/collections/{name}", tags=["Collections"])
async def delete_collection(name: str):
    """Delete a collection."""
    if name not in collections:
        raise HTTPException(status_code=404, detail=f"Collection '{name}' not found")
    
    del collections[name]
    
    return {
        "message": f"Collection '{name}' deleted successfully"
    }



@app.post("/collections/{name}/insert", tags=["Vectors"])
async def insert_vector(name: str, request: InsertRequest):
    """
    Insert a single vector into a collection.
    
    The vector dimension must match the collection's dimension.
    """
    collection = get_collection(name)
    
    # Validate vector dimension
    if len(request.vector) != collection.dimension:
        raise HTTPException(
            status_code=400,
            detail=f"Vector dimension {len(request.vector)} doesn't match collection dimension {collection.dimension}"
        )
    
    try:
        vector = np.array(request.vector, dtype=np.float32)
        collection.insert(
            id=request.id,
            vector=vector,
            metadata=request.metadata
        )
        
        return {
            "message": f"Vector '{request.id}' inserted successfully",
            "id": request.id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/collections/{name}/insert_batch", tags=["Vectors"])
async def insert_batch(name: str, request: BatchInsertRequest):
    """
    Batch insert multiple vectors into a collection.
    
    More efficient than inserting one at a time.
    """
    collection = get_collection(name)
    
    # Validate all vectors
    for item in request.vectors:
        if len(item.vector) != collection.dimension:
            raise HTTPException(
                status_code=400,
                detail=f"Vector '{item.id}' dimension {len(item.vector)} doesn't match collection dimension {collection.dimension}"
            )
    
    try:
        inserted_count = 0
        for item in request.vectors:
            vector = np.array(item.vector, dtype=np.float32)
            collection.insert(
                id=item.id,
                vector=vector,
                metadata=item.metadata
            )
            inserted_count += 1
        
        return {
            "message": f"Batch insert completed",
            "inserted": inserted_count,
            "collection_size": collection.size()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/collections/{name}/upload", tags=["Vectors"])
async def upload_document(
    name: str, 
    file: UploadFile = File(...),
    chunk_size: int = Query(500, gt=0),
    chunk_overlap: int = Query(50, ge=0)
):
    """
    Upload a document (PDF or TXT), process it, and insert into the collection.
    
    The document will be automatically chunked and embedded.
    """
    collection = get_collection(name)
    
    # Validate file type
    if not (file.filename.lower().endswith(".pdf") or file.filename.lower().endswith(".txt")):
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported"
        )
        
    try:
        content = await file.read()
        processed_chunks = doc_processor.process_document(
            filename=file.filename,
            content=content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        if not processed_chunks:
            return {"message": "No text extracted from document", "inserted": 0}
            
        # Insert chunks into collection
        inserted_count = 0
        for item in processed_chunks:
            vector = np.array(item["vector"], dtype=np.float32)
            collection.insert(
                id=item["id"],
                vector=vector,
                metadata=item["metadata"]
            )
            inserted_count += 1
            
        return {
            "message": f"Successfully processed and inserted document '{file.filename}'",
            "inserted_chunks": inserted_count,
            "collection_size": collection.size()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/collections/{name}/search", tags=["Vectors"])
async def search_vectors(name: str, request: SearchRequest):
    """
    Search for similar vectors in a collection.
    
    Returns k nearest neighbors based on the configured distance metric.
    """
    collection = get_collection(name)
    
    # Validate vector dimension
    if len(request.vector) != collection.dimension:
        raise HTTPException(
            status_code=400,
            detail=f"Query vector dimension {len(request.vector)} doesn't match collection dimension {collection.dimension}"
        )
    
    try:
        import time
        start = time.time()
        
        query_vector = np.array(request.vector, dtype=np.float32)
        results = collection.search(
            query=query_vector,
            k=request.k,
            ef=request.ef,
            filters=request.filters
        )
        
        query_time_ms = (time.time() - start) * 1000
        
        # Convert results to dict
        results_dict = [
            {
                "id": r.id,
                "score": r.score,
                "metadata": r.metadata
            }
            for r in results
        ]
        
        return {
            "results": results_dict,
            "query_time_ms": round(query_time_ms, 2),
            "total_results": len(results_dict)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/collections/{name}/search_text", tags=["Vectors"])
async def search_text(name: str, request: SearchTextRequest):
    """
    Search for similar vectors using a text query.
    
    The query text will be automatically embedded using the same model as the document uploader.
    """
    collection = get_collection(name)
    
    try:
        import time
        start = time.time()
        
        # Generate embedding for the query text
        query_vector = doc_processor.get_embeddings([request.text])[0]
        
        # Validate vector dimension matches collection
        if len(query_vector) != collection.dimension:
            raise HTTPException(
                status_code=400,
                detail=f"Query embedding dimension {len(query_vector)} doesn't match collection dimension {collection.dimension}. "
                       f"Hint: Document upload uses 384-dimensional embeddings."
            )
            
        results = collection.search(
            query=query_vector,
            k=request.k,
            ef=request.ef,
            filters=request.filters
        )
        
        query_time_ms = (time.time() - start) * 1000
        
        # Convert results to dict
        results_dict = [
            {
                "id": r.id,
                "score": r.score,
                "metadata": r.metadata
            }
            for r in results
        ]
        
        return {
            "results": results_dict,
            "query_time_ms": round(query_time_ms, 2),
            "total_results": len(results_dict)
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/collections/{name}/vectors/{id}", tags=["Vectors"])
async def get_vector(name: str, id: str):
    """Get a vector by ID."""
    collection = get_collection(name)
    
    result = collection.get(id)
    
    if result is None:
        raise HTTPException(status_code=404, detail=f"Vector '{id}' not found")
    
    # Convert numpy array to list for JSON serialization
    result["vector"] = result["vector"].tolist() if result["vector"] is not None else None
    
    return result


@app.delete("/collections/{name}/vectors/{id}", tags=["Vectors"])
async def delete_vector(name: str, id: str):
    """Delete a vector by ID."""
    collection = get_collection(name)
    
    deleted = collection.delete(id)
    
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Vector '{id}' not found")
    
    return {
        "message": f"Vector '{id}' deleted successfully"
    }



@app.post("/collections/{name}/save", tags=["Persistence"])
async def save_collection(name: str):
    """Save collection to disk."""
    collection = get_collection(name)
    
    try:
        save_path = STORAGE_PATH / name
        collection.save(save_path)
        
        return {
            "message": f"Collection '{name}' saved successfully",
            "path": str(save_path)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/collections/{name}/load", tags=["Persistence"])
async def load_collection(name: str):
    """Load collection from disk."""
    load_path = STORAGE_PATH / name
    
    if not load_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No saved collection found at {load_path}"
        )
    
    try:
        collection = Collection.load(load_path)
        collections[name] = collection
        
        return {
            "message": f"Collection '{name}' loaded successfully",
            "size": collection.size()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))




@app.get("/collections/{name}/stats", tags=["Statistics"])
async def get_collection_stats(name: str):
    """Get detailed statistics about a collection."""
    collection = get_collection(name)
    stats = collection.get_stats()
    
    return {
        "statistics": stats
    }



if __name__ == "__main__":
    import uvicorn
    
    print(" Documentation: http://localhost:8000/docs")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
