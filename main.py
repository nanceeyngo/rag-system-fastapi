from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional, Dict, Any
import os
import json
import uuid
from io import BytesIO
import dotenv
import re

# Vector DB
import chromadb
from chromadb.config import Settings as ChromaSettings

# Embeddings
from sentence_transformers import SentenceTransformer

# Set up Gemini
import google.generativeai as genai

# File parsing
try:
    import PyPDF2
except:
    PyPDF2 = None

try:
    import docx
except:
    docx = None

import numpy as np

# Load environment variables from .env file
dotenv.load_dotenv()

# -------------------- Configuration --------------------
# Required environment variables (loaded from .env)
HF_API_KEY = os.getenv("HF_API_KEY")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "nvidia/nemotron-nano-12b-v2-vl:free")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "gemini-2.5-flash")
CHROMA_DB_HOST = os.getenv("CHROMA_DB_HOST", "localhost:8000")
RAG_DATA_DIR = os.getenv("RAG_DATA_DIR", "./data")
CHUNK_LENGTH = int(os.getenv("CHUNK_LENGTH", "500"))
PORT = int(os.getenv("PORT", "8000"))

# Optional with defaults (loaded from .env)
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "5"))
CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_data")

# Validate required environment variables
def validate_env_variables():
    """Validate that required environment variables are set"""
    errors = []
    
    if not GEMINI_API_KEY:
        errors.append("GEMINI_API_KEY is not set in .env file")
    
    if not HF_API_KEY:
        print("Warning: HF_API_KEY is not set in .env file. Using fallback embedding model.")
    
    # Warn about Chroma DB host (not required for local persistence)
    if not CHROMA_DB_HOST:
        print("Warning: CHROMA_DB_HOST is not set in .env file. Using local persistence.")
    
    if errors:
        print("\nEnvironment configuration errors:")
        for error in errors:
            print(f"   - {error}")
        print("\nPlease check your .env file and ensure all required variables are set.")
        print("You can copy the .env.example file to .env and fill in your API keys.")
        return False
    
    return True

# Create necessary directories
os.makedirs(RAG_DATA_DIR, exist_ok=True)
os.makedirs(CHROMA_PERSIST_DIRECTORY, exist_ok=True)

app = FastAPI(title="RAG System API", description="Retrieval-Augmented Generation System", version="1.0.0")
app.add_middleware(
    CORSMiddleware, 
    allow_origins=["*"], 
    allow_methods=["*"], 
    allow_headers=["*"]
)

# -------------------- Helper Classes --------------------
class EmbeddingService:
    def __init__(self):
        self.model = None
        self.initialize_model()
    
    def initialize_model(self):
        """Initialize the embedding model"""
        try:
            # Use a reliable model that works
            model_name = "all-MiniLM-L6-v2"
            
            # If HF_API_KEY is provided, try to use the specified model
            if HF_API_KEY and EMBED_MODEL_NAME:
                try:
                    # Try to load the specified model
                    self.model = SentenceTransformer(
                        EMBED_MODEL_NAME,
                        token=HF_API_KEY
                    )
                    print(f"Embedding model loaded: {EMBED_MODEL_NAME}")
                except Exception as e:
                    print(f"Failed to load {EMBED_MODEL_NAME}: {e}")
                    print(f"Using fallback model: {model_name}")
                    self.model = SentenceTransformer(model_name)
            else:
                self.model = SentenceTransformer(model_name)
                print(f"Embedding model loaded: {model_name}")
                
        except Exception as e:
            print(f"Error loading embedding model: {e}")
            self.model = None
    
    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts"""
        if not self.model:
            error_msg = "ERROR: Embedding model not initialized. Please check your HF_API_KEY and model configuration."
            print(f"\n{error_msg}\n")
            raise RuntimeError(error_msg)
    
        if not texts:
            error_msg = "ERROR: No texts provided for embedding"
            print(f"\n{error_msg}\n")
            raise ValueError(error_msg)
    
        try:
            print(f"Generating embeddings for {len(texts)} text(s)...")
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            print(f"Embeddings generated successfully")
            return embeddings.tolist()
        except Exception as e:
            error_msg = f"ERROR: Failed to generate embeddings: {str(e)}"
            print(f"\n{error_msg}\n")
            raise RuntimeError(error_msg)

class ChromaManager:
    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service
        self.client = None
        self.collection = None
        self.initialize_client()
    
    def initialize_client(self):
        """Initialize ChromaDB client and collection"""
        try:
            # Initialize ChromaDB client
            self.client = chromadb.PersistentClient(
                path=CHROMA_PERSIST_DIRECTORY
            )
            
            # Get or create collection
            try:
                self.collection = self.client.get_collection(CHROMA_COLLECTION_NAME)
                print(f"Loaded existing collection: {CHROMA_COLLECTION_NAME}")
            except:
                self.collection = self.client.create_collection(
                    name=CHROMA_COLLECTION_NAME,
                    # Note: No embedding_function parameter - embeddings would be computed manually using our embedding model
                )
                print(f"Created new collection: {CHROMA_COLLECTION_NAME}")
                
        except Exception as e:
            print(f"Error initializing ChromaDB: {e}")
            # Fallback to ephemeral client
            self.client = chromadb.EphemeralClient()
            self.collection = self.client.create_collection(
                name=CHROMA_COLLECTION_NAME,
                # Note: No embedding_function parameter - embeddings would be computed manually using our embedding model
            )
    
    def add_documents(self, documents: List[Dict[str, Any]], context: str) -> bool:
        """Add documents to ChromaDB collection with context"""
        if not documents:
            return False
        
        # Generate unique IDs if not provided
        ids = []
        texts = []
        metadatas = []
        
        for doc in documents:
            doc_id = doc.get("id", str(uuid.uuid4()))
            ids.append(doc_id)
            texts.append(doc["text"])
            metadatas.append({
                "context": context,
                "source": doc.get("metadata", {}).get("source", "uploaded"),
                "filename": doc.get("metadata", {}).get("filename", "unknown"),
                "chunk_index": doc.get("metadata", {}).get("chunk_index", 0),
                "document_id": doc.get("metadata", {}).get("document_id", ""),
                **doc.get("metadata", {})
            })
        
        # MANUALLY compute embeddings for all texts
        print(f"Computing embeddings for {len(texts)} documents...")
        embeddings = self.embedding_service.get_embeddings(texts)
        
        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings, # Pass pre-computed embeddings
                documents=texts,
                metadatas=metadatas
            )
            print(f"Added {len(documents)} documents to collection with context: {context}")
            return True
        except Exception as e:
            print(f"Error adding documents: {e}")
            return False
    
    def search(self, query: str, context: Optional[str] = None, n_results: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents, optionally filtered by context - MANUALLY computing query embedding."""
        try:
            # MANUALLY compute embedding for the query
            query_embedding = self.embedding_service.get_embeddings([query])[0]
            
            # Build filter if context is provided
            where_filter = {"context": context} if context else None
            
            # Query with pre-computed embedding
            results = self.collection.query(
                query_embeddings=[query_embedding], # Use pre-computed embedding
                n_results=min(n_results, MAX_CHUNKS),
                where=where_filter
            )
            
            # Format results
            formatted_results = []
            if results["documents"] and results["documents"][0]:
                for i, (doc, metadata, distance) in enumerate(zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0] if results["distances"][0] else [0] * len(results["documents"][0])
                )):
                    formatted_results.append({
                        "text": doc,
                        "metadata": metadata,
                        "score": 1 - distance if distance is not None else 1.0,
                        "rank": i + 1
                    })
            
            return formatted_results
        except Exception as e:
            print(f"Error searching: {e}")
            return []
    
    def clear_context(self, context: str) -> bool:
        """Clear all documents with a specific context from collection"""
        try:
            # Get all documents with this context
            results = self.collection.get(where={"context": context})
            
            if results["ids"]:
                # Delete them
                self.collection.delete(ids=results["ids"])
                print(f"Deleted {len(results['ids'])} documents with context: {context}")
            
            return True
        except Exception as e:
            print(f"Error clearing context: {e}")
            return False
    
    def clear_all(self) -> bool:
        """Clear all documents from collection"""
        try:
            self.client.delete_collection(CHROMA_COLLECTION_NAME)
            self.collection = self.client.create_collection(
                name=CHROMA_COLLECTION_NAME,
            )
            print("Collection cleared")
            return True
        except Exception as e:
            print(f"Error clearing collection: {e}")
            return False
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        try:
            count = self.collection.count()
            
            # Get unique contexts
            all_docs = self.collection.get()
            contexts = set()
            for metadata in all_docs.get("metadatas", []):
                if metadata and "context" in metadata:
                    contexts.add(metadata["context"])
            
            return {
                "document_count": count,
                "context_count": len(contexts),
                "contexts": list(contexts),
                "collection_name": CHROMA_COLLECTION_NAME
            }
        except Exception as e:
            print(f"Error getting stats: {e}")
            return {"document_count": 0, "contexts": [], "collection_name": CHROMA_COLLECTION_NAME}

class RAGProcessor:
    def __init__(self):
        self.llm = None
        self.initialize_llm()
    
    def initialize_llm(self):
        """Initialize the Gemini LLM"""
        try:
            genai.configure(api_key=GEMINI_API_KEY)
            self.llm = genai.GenerativeModel(LLM_MODEL_NAME)
            print(f"LLM initialized: {LLM_MODEL_NAME}")
        except Exception as e:
            print(f"Error initializing LLM: {e}")
            print(f"Please check your GEMINI_API_KEY in the .env file")
            self.llm = None
    
    def semantic_chunking(self, text: str, chunk_length: int = None) -> List[str]:
        """Split text into semantic chunks"""
        if chunk_length is None:
            chunk_length = CHUNK_LENGTH
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Split by sentences first
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            # Check if adding this sentence would exceed chunk length
            if len(current_chunk) + len(sentence) + 1 <= chunk_length:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
            else:
                # If current chunk has content, save it
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = sentence
                else:
                    # If sentence itself is longer than chunk length, split it
                    if len(sentence) > chunk_length:
                        # Split by words
                        words = sentence.split()
                        temp_chunk = ""
                        
                        for word in words:
                            if len(temp_chunk) + len(word) + 1 <= chunk_length:
                                if temp_chunk:
                                    temp_chunk += " " + word
                                else:
                                    temp_chunk = word
                            else:
                                if temp_chunk:
                                    chunks.append(temp_chunk)
                                temp_chunk = word
                        
                        if temp_chunk:
                            current_chunk = temp_chunk
                    else:
                        current_chunk = sentence
        
        # Add the last chunk if it exists
        if current_chunk:
            chunks.append(current_chunk)
        
        # Filter out empty chunks
        chunks = [chunk for chunk in chunks if chunk.strip()]
        
        return chunks
    
    def rechunk_text(self, text: str, new_chunk_length: int) -> Dict[str, Any]:
        """Rechunk text with new chunk length"""
        chunks = self.semantic_chunking(text, new_chunk_length)
        
        return {
            "chunks": chunks,
            "total_chunks": len(chunks),
            "chunk_length": new_chunk_length,
            "original_text_length": len(text)
        }
    
    def process_query(self, query: str, context_chunks: List[Dict[str, Any]]) -> str:
        """Generate response using LLM with retrieved context"""
        if not self.llm:
            return "Error: LLM not initialized. Please check your GEMINI_API_KEY in the .env file."
        
        if not context_chunks:
            # If no context found, clearly indicate that no relevant information was found
            return "No relevant information found in the provided documents to answer this question. Please ensure you have uploaded relevant documents or try rephrasing your query."
            
            # Prepare context
        context = "\n\n---\n\n".join([chunk["text"] for chunk in context_chunks[:3]])  # Use top 3 chunks
            
            # Create prompt
        prompt = f"""Based on the following context, answer the question. If the context doesn't contain relevant information, say so.

Context:
{context}

Question: {query}

Answer: """
        
        try:
            response = self.llm.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error generating response: {str(e)}"

# -------------------- Initialize Components --------------------
print("=" * 70)
print("Initializing RAG System...")
print("=" * 70)

# Validate environment variables
if not validate_env_variables():
    print("\nContinuing with limited functionality...")
    print("   Some features may not work without proper API keys.")
    print("=" * 70)

embedding_service = EmbeddingService()
chroma_manager = ChromaManager(embedding_service)
rag_processor = RAGProcessor()

print("=" * 70)
print("RAG System Initialized Successfully!")
print("Note: Using MANUAL embedding computation (not ChromaDB's built-in function)")
print("=" * 70)

# -------------------- Helper Functions --------------------
def extract_text(filename: str, content: bytes) -> str:
    """Extract text from various file formats"""
    lower = filename.lower()
    
    # Text files
    if lower.endswith(".txt") or lower.endswith(".md"):
        try:
            return content.decode("utf-8")
        except:
            return content.decode("latin-1", errors="ignore")

    # PDF files
    if lower.endswith(".pdf"):
        if PyPDF2 is None:
            raise HTTPException(500, "PyPDF2 not installed. Install with: pip install PyPDF2")

        reader = PyPDF2.PdfReader(BytesIO(content))
        txt = []
        for p in reader.pages:
            try:
                txt.append(p.extract_text() or "")
            except:
                txt.append("")
        
        return "\n".join(txt)

    # Word documents
    if lower.endswith(".docx"):
        if docx is None:
            raise HTTPException(500, "python-docx not installed. Install with: pip install python-docx")

        d = docx.Document(BytesIO(content))
        return "\n".join([p.text for p in d.paragraphs])

    # Try to decode as text
    try:
        return content.decode("utf-8")
    except:
        return content.decode("latin-1", errors="ignore")

def save_file_to_data_dir(context: str, filename: str, content: bytes) -> str:
    """Save uploaded file to data directory with context"""
    # Create context directory
    ctx_dir = os.path.join(RAG_DATA_DIR, context)
    os.makedirs(ctx_dir, exist_ok=True)
    
    # Save file
    filepath = os.path.join(ctx_dir, filename)
    with open(filepath, "wb") as f:
        f.write(content)
    
    return filepath

# -------------------- API Endpoints --------------------
@app.on_event("startup")
async def startup_event():
    """Initialize components on startup"""
    print("=" * 50)
    print("RAG System Starting...")
    print("=" * 50)
    print(f"Server running on port: {PORT}")
    print(f"Data Directory: {RAG_DATA_DIR}")
    print(f"Chunk Length: {CHUNK_LENGTH}")
    print(f"Embedding Model: {EMBED_MODEL_NAME}")
    print(f"LLM Model: {LLM_MODEL_NAME}")
    print(f"ChromaDB Collection: {CHROMA_COLLECTION_NAME}")
    print("Embedding Mode: MANUAL (not using ChromaDB's embedding function)")
    print("=" * 50)
    print("Available endpoints:")
    print("  POST /upload     - Upload a document")
    print("  POST /prompt     - Query the RAG system")
    print("  POST /rechunk    - Rechunk text")
    print("  GET  /           - API information")
    print("  GET  /health     - Health check")
    print("  GET  /stats      - Collection statistics")
    print("=" * 50)

@app.post("/upload")
async def upload(
    files: List[UploadFile] = File(...),
    context: Optional[str] = Form(None)
):
    """
    Upload one or more files and process them for RAG.
    
    Parameters:
    - files: List of files to upload
    - context: Optional context name to group documents (defaults to auto-generated)
    """
    if context is None:
        context = f"context-{uuid.uuid4().hex[:8]}"
    
    print(f"Uploading {len(files)} file(s) with context: {context}")
    
    total_chunks = 0
    uploaded_files = []
    
    for file in files:
        try:
            # Read file content
            content = await file.read()
            
            if not content:
                print(f"File {file.filename} is empty, skipping")
                continue
            
            # Extract text from file
            text = extract_text(file.filename, content)
            
            if not text.strip():
                print(f"Could not extract text from {file.filename}, skipping")
                continue
            
            # Save file to data directory
            filepath = save_file_to_data_dir(context, file.filename, content)
            
            # Generate chunks from the text
            chunks = rag_processor.semantic_chunking(text)
            
            # Prepare documents for ChromaDB
            documents = []
            document_id = str(uuid.uuid4())
            
            for i, chunk in enumerate(chunks):
                chunk_id = f"{document_id}_chunk_{i}"
                documents.append({
                    "id": chunk_id,
                    "text": chunk,
                    "metadata": {
                        "source": file.filename,
                        "filename": file.filename,
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                        "document_id": document_id,
                        "filepath": filepath
                    }
                })
            
            # Add to ChromaDB
            success = chroma_manager.add_documents(documents, context)
            
            if success:
                total_chunks += len(chunks)
                uploaded_files.append({
                    "filename": file.filename,
                    "chunks": len(chunks),
                    "text_length": len(text)
                })
                print(f"Processed {file.filename}: {len(chunks)} chunks")
            else:
                print(f"Failed to add {file.filename} to vector store")
                
        except Exception as e:
            print(f"Error processing {file.filename}: {e}")
            continue
    
    if total_chunks == 0:
        raise HTTPException(status_code=400, detail="No valid files processed")
    
    return {
        "message": "Files uploaded and processed successfully",
        "context": context,
        "total_chunks": total_chunks,
        "files_processed": len(uploaded_files),
        "files": uploaded_files
    }

@app.post("/prompt")
async def prompt(
    query: str = Form(...),
    context: Optional[str] = Form(None)
):
    """
    Query the RAG system with a specific context.
    
    Parameters:
    - query: The question to ask
    - context: Optional context name to search within (if not provided, searches all contexts)
    """
    print(f"Processing query: '{query}' with context: {context or 'all'}")
    
    # Search for relevant chunks
    search_results = chroma_manager.search(query, context, n_results=5)
    
    print(f"Found {len(search_results)} relevant chunks")
    
    # Generate response using LLM
    answer = rag_processor.process_query(query, search_results)
    
    # Prepare sources
    sources = []
    for result in search_results:
        sources.append({
            "text": result["text"][:200] + "..." if len(result["text"]) > 200 else result["text"],
            "source": result["metadata"].get("filename", "Unknown"),
            "context": result["metadata"].get("context", "Unknown"),
            "score": round(result["score"], 3),
            "rank": result["rank"]
        })
    
    print(f"Generated answer of {len(answer)} characters")
    
    return {
        "answer": answer,
        "sources": sources,
        "query": query,
        "context_used": context,
        "chunks_retrieved": len(sources)
    }

@app.post("/rechunk")
async def rechunk(payload: dict):
    """
    Rechunk text with custom chunk length.
    
    Parameters (in JSON payload):
    - text: The text to rechunk
    - chunk_length: Optional custom chunk length (defaults to CHUNK_LENGTH from .env)
    """
    try:
        # Validate payload
        if "text" not in payload:
            raise HTTPException(status_code=400, detail="Missing 'text' in payload")
        
        text = payload["text"]
        chunk_length = payload.get("chunk_length", CHUNK_LENGTH)
        
        print(f"Rechunking text of {len(text)} characters with chunk length {chunk_length}")
        
        # Rechunk the text
        result = rag_processor.rechunk_text(text, chunk_length)
        
        print(f"Created {result['total_chunks']} chunks")
        
        return {
            "chunks": result["chunks"],
            "total_chunks": result["total_chunks"],
            "chunk_length": result["chunk_length"],
            "original_text_length": result["original_text_length"]
        }
        
    except Exception as e:
        print(f"Rechunk error: {e}")
        raise HTTPException(status_code=500, detail=f"Rechunking failed: {str(e)}")

@app.get("/contexts")
async def list_contexts():
    """List all available contexts in the system"""
    stats = chroma_manager.get_collection_stats()
    return {
        "contexts": stats.get("contexts", []),
        "total_contexts": stats.get("context_count", 0),
        "total_documents": stats.get("document_count", 0)
    }

@app.delete("/context/{context_name}")
async def delete_context(context_name: str):
    """Delete a specific context and all its documents"""
    success = chroma_manager.clear_context(context_name)
    
    if success:
        return {"message": f"Context '{context_name}' deleted successfully"}
    else:
        raise HTTPException(status_code=500, detail=f"Failed to delete context '{context_name}'")

@app.delete("/clear")
async def clear_all():
    """Clear all documents from the collection"""
    success = chroma_manager.clear_all()
    
    if success:
        return {"message": "All documents cleared successfully"}
    else:
        raise HTTPException(status_code=500, detail="Failed to clear documents")

@app.get("/health")
async def health():
    """Health check endpoint"""
    stats = chroma_manager.get_collection_stats()
    return {
        "status": "healthy",
        "chroma_db": "connected" if chroma_manager.client else "disconnected",
        "llm": "connected" if rag_processor.llm else "disconnected",
        "embedding_service": "ready" if embedding_service.model else "fallback",
        "embedding_mode": "manual", 
        "collection_stats": stats,
        "environment": {
            "llm_model": LLM_MODEL_NAME,
            "embed_model": EMBED_MODEL_NAME,
            "chunk_length": CHUNK_LENGTH
        }
    }

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "RAG System API",
        "version": "1.0.0",
        "description": "Retrieval-Augmented Generation System with FastAPI",
        "note": "Using MANUAL embedding computation (not ChromaDB's built-in embedding function)",
        "endpoints": {
            "POST /upload": "Upload files with optional context",
            "POST /prompt": "Query with context (form data: query, context)",
            "POST /rechunk": "Rechunk text (JSON: text, chunk_length)",
            "GET /contexts": "List all contexts",
            "DELETE /context/{name}": "Delete a context",
            "DELETE /clear": "Clear all documents",
            "GET /health": "Health check",
            "GET /": "This information"
        },
        "documentation": {
            "swagger": "/docs",
            "redoc": "/redoc"
        },
        "configuration": {
            "chunk_length": CHUNK_LENGTH,
            "embedding_model": EMBED_MODEL_NAME,
            "llm_model": LLM_MODEL_NAME,
            "data_directory": RAG_DATA_DIR,
            "max_chunks": MAX_CHUNKS,
            "chroma_collection": CHROMA_COLLECTION_NAME
        }
    }