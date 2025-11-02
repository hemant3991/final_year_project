#!/usr/bin/env python3
"""
build_faiss_index_cpu.py
----------------------------------
Combines all embedding shards into a single FAISS index.
Optimized for CPU (large-scale, memory-safe).

✅ Streams each shard sequentially (no RAM overload)
✅ Supports millions of embeddings
✅ Uses FAISS IndexFlatIP for cosine similarity
✅ Saves index and combined metadata safely
✅ Perfect for environments without GPU FAISS utilities
"""

import os
import faiss
import numpy as np
import pickle
from tqdm import tqdm
from pathlib import Path

# ================================
# CONFIG
# ================================
EMB_DIR = Path("data/embeddings_e5")   # Folder containing *.npy + *.pkl
OUT_INDEX = Path("data/faiss_index_bge_cpu.index")
OUT_META = Path("data/faiss_metadata_cpu.pkl")
# ================================


def load_shards(emb_dir):
    """Yield (embeddings, metadata) pairs from disk one by one."""
    emb_files = sorted(emb_dir.glob("embeddings_*.npy"))
    for emb_path in tqdm(emb_files, desc="📦 Loading shards"):
        shard_id = emb_path.stem.split("_")[-1]
        meta_path = emb_dir / f"metadata_{shard_id}.pkl"

        emb = np.load(emb_path)
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)

        yield emb, meta


def build_faiss_index_cpu(emb_dir, out_index, out_meta):
    """Sequentially builds a large FAISS index on CPU."""
    all_meta = []
    index = None

    for emb, meta in load_shards(emb_dir):
        # Extend global metadata list
        all_meta.extend(meta)
        emb = np.ascontiguousarray(emb, dtype=np.float32)

        # Initialize FAISS index if not created
        if index is None:
            dim = emb.shape[1]
            index = faiss.IndexFlatIP(dim)  # Inner Product (normalized = cosine)
            print(f"🧠 Initialized FAISS IndexFlatIP (dim={dim})")

        # Add vectors to index
        index.add(emb)
        print(f"   ➕ Added {emb.shape[0]:,} vectors → Total in index: {index.ntotal:,}")

    # Save FAISS index
    print("\n💾 Saving FAISS index to disk...")
    faiss.write_index(index, str(out_index))
    print(f"✅ Saved index → {out_index}")

    # Save metadata
    print(f"💾 Saving combined metadata ({len(all_meta):,} records)...")
    with open(out_meta, "wb") as f:
        pickle.dump(all_meta, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"✅ Saved metadata → {out_meta}")

    print("\n🎉 FAISS index successfully built and saved!")


if __name__ == "__main__":
    build_faiss_index_cpu(EMB_DIR, OUT_INDEX, OUT_META)