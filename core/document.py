import io
from typing import List, Dict, Any, Optional
import PyPDF2
from sentence_transformers import SentenceTransformer
import numpy as np

class DocumentProcessor:
    """Handles document parsing, chunking, and embedding generation."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize the processor with an embedding model."""
        self.model = SentenceTransformer(model_name)
        
    def extract_text_from_pdf(self, file_content: bytes) -> str:
        """Extract text from a PDF file."""
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text
    
    def extract_text_from_txt(self, file_content: bytes) -> str:
        """Extract text from a TXT file."""
        return file_content.decode("utf-8")
    
    def chunk_text(self, text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks."""
        if not text:
            return []
            
        words = text.split()
        chunks = []
        
        # Simple word-based chunking
        for i in range(0, len(words), chunk_size - chunk_overlap):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk:
                chunks.append(chunk)
                
        return chunks
    
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        if not texts:
            return np.array([], dtype=np.float32)
        return self.model.encode(texts)
    
    def process_document(
        self, 
        filename: str, 
        content: bytes, 
        chunk_size: int = 500, 
        chunk_overlap: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Process a document and return a list of chunks with embeddings and metadata.
        """
        if filename.lower().endswith(".pdf"):
            text = self.extract_text_from_pdf(content)
        elif filename.lower().endswith(".txt"):
            text = self.extract_text_from_txt(content)
        else:
            raise ValueError(f"Unsupported file type: {filename}")
            
        chunks = self.chunk_text(text, chunk_size, chunk_overlap)
        if not chunks:
            return []
            
        embeddings = self.get_embeddings(chunks)
        
        results = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            results.append({
                "id": f"{filename}_chunk_{i}",
                "vector": embedding.tolist(),
                "metadata": {
                    "source": filename,
                    "chunk_index": i,
                    "text": chunk[:200] + "..." if len(chunk) > 200 else chunk,
                    "full_text": chunk # Storing full text in metadata for retrieval
                }
            })
            
        return results
