"""
Retrieval-Augmented Generation (RAG) Engine for Resume-based Q&A
Handles document loading, chunking, embedding, and retrieval
"""

import os
import io
from typing import List, Tuple, Optional
import numpy as np

# Import RAG dependencies with error handling
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("Warning: sentence-transformers not available. Install with: pip install sentence-transformers")
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    print("Warning: faiss not available. Install with: pip install faiss-cpu")
    FAISS_AVAILABLE = False

# PDF processing
try:
    import PyPDF2
    PYPDF2_AVAILABLE = True
except ImportError:
    print("Warning: PyPDF2 not available. Install with: pip install PyPDF2")
    PYPDF2_AVAILABLE = False


class ResumeRAG:
    """RAG engine for resume-based question answering"""
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize RAG engine
        
        Args:
            embedding_model: Name of sentence-transformers model to use
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE or not FAISS_AVAILABLE:
            raise ImportError("Required RAG dependencies not available. Install: pip install sentence-transformers faiss-cpu")
        
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        # Storage
        self.chunks: List[str] = []
        self.index: Optional[faiss.Index] = None
        self.is_loaded = False
        
        print(f"RAG Engine initialized with model: {embedding_model}")
    
    def load_resume(self, file_path_or_content) -> bool:
        """
        Load resume from file path or file content
        
        Args:
            file_path_or_content: Either file path string or file content
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Handle different input types
            if isinstance(file_path_or_content, str):
                if os.path.exists(file_path_or_content):
                    with open(file_path_or_content, 'rb') as f:
                        content = f.read()
                else:
                    content = file_path_or_content.encode('utf-8')
            else:
                # Assume it's file-like object (from Gradio upload)
                content = file_path_or_content.read()
            
            # Determine file type and extract text
            if content.startswith(b'%PDF'):
                text = self._extract_pdf_from_bytes(content)
            else:
                # Assume text file
                text = content.decode('utf-8', errors='ignore')
            
            if not text.strip():
                print("Error: No text extracted from resume")
                return False
            
            # Process the text
            self.chunks = self.chunk_text(text)
            if not self.chunks:
                print("Error: No chunks created from resume")
                return False
            
            # Build search index
            self.build_index()
            self.is_loaded = True
            
            print(f"Resume loaded successfully: {len(self.chunks)} chunks created")
            return True
            
        except Exception as e:
            print(f"Error loading resume: {e}")
            return False
    
    def _extract_pdf_from_bytes(self, pdf_bytes: bytes) -> str:
        """Extract text from PDF bytes"""
        if not PYPDF2_AVAILABLE:
            raise ImportError("PyPDF2 not available for PDF processing")
        
        text = ""
        try:
            pdf_file = io.BytesIO(pdf_bytes)
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text += page.extract_text() + "\n"
                
        except Exception as e:
            print(f"Error extracting PDF text: {e}")
            raise
        
        return text
    
    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
        """
        Split text into overlapping chunks
        
        Args:
            text: Input text to chunk
            chunk_size: Maximum characters per chunk
            overlap: Number of characters to overlap between chunks
            
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # Don't create tiny chunks at the end
            if end >= len(text):
                chunks.append(text[start:].strip())
                break
            
            # Try to break at sentence or word boundaries
            chunk = text[start:end]
            
            # Look for sentence endings (., !, ?)
            for i in range(len(chunk) - 1, max(0, len(chunk) - 100), -1):
                if chunk[i] in '.!?':
                    end = start + i + 1
                    chunk = text[start:end]
                    break
            
            chunks.append(chunk.strip())
            
            # Move start position with overlap
            start = end - overlap if end - overlap > start else end
        
        # Filter out empty chunks
        return [chunk for chunk in chunks if chunk.strip()]
    
    def build_index(self) -> bool:
        """
        Build FAISS index from chunks
        
        Returns:
            bool: True if successful, False otherwise
        """
        if not self.chunks:
            print("Error: No chunks to index")
            return False
        
        try:
            # Generate embeddings for all chunks
            print("Generating embeddings for chunks...")
            embeddings = self.embedding_model.encode(
                self.chunks,
                convert_to_numpy=True,
                show_progress_bar=True
            )
            
            # Create FAISS index
            self.index = faiss.IndexFlatL2(self.embedding_dim)
            self.index.add(embeddings.astype(np.float32))
            
            print(f"FAISS index built with {len(self.chunks)} vectors")
            return True
            
        except Exception as e:
            print(f"Error building index: {e}")
            return False
    
    def retrieve(self, query: str, top_k: int = 3) -> List[str]:
        """
        Retrieve relevant chunks for a query
        
        Args:
            query: Search query
            top_k: Number of chunks to retrieve
            
        Returns:
            List of relevant text chunks
        """
        if not self.is_loaded or not self.index:
            print("Warning: No resume loaded for retrieval")
            return []
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query])
            query_embedding = query_embedding.astype(np.float32)
            
            # Search index
            distances, indices = self.index.search(query_embedding, min(top_k, len(self.chunks)))
            
            # Retrieve chunks
            retrieved_chunks = []
            for i, idx in enumerate(indices[0]):
                if 0 <= idx < len(self.chunks):
                    retrieved_chunks.append(self.chunks[idx])
            
            return retrieved_chunks
            
        except Exception as e:
            print(f"Error during retrieval: {e}")
            return []
    
    def clear(self):
        """Clear all loaded data"""
        self.chunks = []
        self.index = None
        self.is_loaded = False
        print("RAG engine cleared")


# Global RAG instance
rag_engine = None


def initialize_rag() -> ResumeRAG:
    """Initialize global RAG engine"""
    global rag_engine
    if rag_engine is None:
        rag_engine = ResumeRAG()
    return rag_engine


def get_rag_engine() -> Optional[ResumeRAG]:
    """Get global RAG engine instance"""
    return rag_engine


def clear_rag_engine():
    """Clear global RAG engine"""
    global rag_engine
    if rag_engine:
        rag_engine.clear()
        rag_engine = None
