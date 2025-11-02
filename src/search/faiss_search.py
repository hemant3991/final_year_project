import os
import faiss
import numpy as np
import pickle
import torch
from pathlib import Path
from typing import List, Tuple, Dict, Any
from sentence_transformers import SentenceTransformer

# ---------------- CONFIG ----------------
# Paths to the fully built production index and metadata
INDEX_PATH = Path("data/embeddings/faiss_index_bge_cpu.index")
META_PATH = Path("data/embeddings/faiss_metadata_cpu.pkl")

# Model used for encoding the query (must match the model used for documents)
MODEL_NAME = "BAAI/bge-m3" 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ----------------------------------------

class FaissRetriever:
    """
    Manages the FAISS index and performs high-speed semantic retrieval.
    """
    def __init__(self, index_path: Path, meta_path: Path, model_name: str, device: str):
        self.index_path = index_path
        self.meta_path = meta_path
        
        print(f"🔗 Initializing Semantic Retriever...")
        
        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"FATAL: Index files not found. Run Phase 2.2 first. Missing: {index_path.name}"
            )

        # Load the index in memory-mapped mode to reduce memory usage
        self.index = faiss.read_index(str(index_path), faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
        
        # Load metadata
        with open(meta_path, "rb") as f:
            self.meta = pickle.load(f)
        
        self.model = SentenceTransformer(model_name, device=device)
        print(f"✅ FAISS Index loaded ({self.index.ntotal:,} vectors). Model ready on {device}.")

    def semantic_query(self, query: str, top_k: int = 500) -> List[Tuple[str, float]]:
        """
        Encodes a query and searches the FAISS index.
        
        Returns: A list of (display_key, similarity_score) tuples.
        """
        if not query:
            return []

        # 1. Encode the query (GPU accelerated if available)
        # Use normalize_embeddings=True to match the indexed vectors
        q_emb = self.model.encode([query], normalize_embeddings=True).astype(np.float32)

        # 2. Search the HNSW index (CPU operation)
        # D = distances/scores, I = indices/IDs
        D, I = self.index.search(q_emb, top_k)
        
        results = []
        
        # 3. Map FAISS IDs (I) back to patent metadata (self.meta)
        for score, idx in zip(D[0], I[0]):
            # If the score is IP, it's already cosine similarity [0, 1] for normalized vectors
            # The metadata index (idx) is the row number in the combined metadata list (self.meta)
            display_key = self.meta[idx]['display_key']
            results.append((display_key, float(score)))

        return results

    def get_document_meta(self, display_key: str) -> Dict[str, Any]:
        """Utility to look up the full metadata for a patent by its display_key."""
        # Note: This is an inefficient lookup and should be optimized in a real DB, 
        # but serves for retrieval context mapping.
        for doc in self.meta:
            if doc['display_key'] == display_key:
                return doc
        return {}


# --- Example Usage (Integration Test) ---
if __name__ == "__main__":
    # Ensure the model is loaded on GPU if possible
    retriever = FaissRetriever(INDEX_PATH, META_PATH, MODEL_NAME, DEVICE)

    test_query = "Method for rapid heat removal from solid state batteries"
    print(f"\n🔍 Searching semantically: '{test_query}'")
    
    # Perform the semantic search
    results = retriever.semantic_query(test_query, top_k=5)
    
    if results:
        print(f"Found {len(results)} Semantic results:")
        for rank, (key, score) in enumerate(results):
            meta = retriever.get_document_meta(key)
            print(f"Rank {rank+1}. Key: {key} (Score: {score:.4f}) Title: {meta.get('title')}")
    else:
        print("No semantic results found.")