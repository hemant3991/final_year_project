#!/usr/bin/env python3
"""
precompute_embeddings_optimized.py — Phase 2.1 (GPU Hybrid)
-----------------------------------------------------------
Optimized dense embedding generation for BGE-M3 / E5-Large-V2.

✅ GPU + FP16 mixed precision
✅ Adaptive batching (prevents CUDA OOM)
✅ ETA, progress, and memory usage tracking
✅ Safe, atomic saves (.npy and .pkl)
✅ Shard resuming (skips completed)
✅ Auto normalization (L2)
✅ Compatible with Lightning Studio

Usage:
    python precompute_embeddings_optimized.py
"""

import os
import math
import time
import pickle
import duckdb
import numpy as np
import torch
import psutil
from tqdm import tqdm
from pathlib import Path
from sentence_transformers import SentenceTransformer

# =====================================================
# CONFIGURATION
# =====================================================
PARQUET_PATH = Path("data/processed/patents_clean_final.parquet")
OUT_DIR = Path("data/embeddings_e5")
MODEL_NAME = "BAAI/bge-m3"     # You can switch to "intfloat/e5-large-v2" if desired
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SHARD_SIZE = 50_000
BATCH_SIZE = 64  # Adjust based on GPU memory
# =====================================================


# ---------------- Utility Helpers ----------------
def get_mem_usage():
    """Return (RAM_used_GB, RAM_total_GB, VRAM_used_GB, VRAM_total_GB)"""
    ram = psutil.virtual_memory()
    ram_used = ram.used / (1024 ** 3)
    ram_total = ram.total / (1024 ** 3)
    if torch.cuda.is_available():
        vram_used = torch.cuda.memory_allocated() / (1024 ** 3)
        vram_total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    else:
        vram_used = vram_total = 0
    return ram_used, ram_total, vram_used, vram_total


def safe_save_numpy(path, arr):
    """Atomically save NumPy array (avoids .npy.npy double-extension bug)."""
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def safe_save_pickle(path, obj):
    """Atomically save pickle file safely."""
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def safe_encode(model, texts, init_bs, device):
    """Encode with adaptive batching and automatic normalization."""
    bs = init_bs
    while True:
        try:
            emb = model.encode(
                texts,
                batch_size=bs,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=False  # normalize manually
            )
            emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
            return emb.astype(np.float32)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                new_bs = max(8, bs // 2)
                print(f"⚠️ CUDA OOM → reducing batch size {bs} → {new_bs}")
                if new_bs == bs:
                    raise
                bs = new_bs
            else:
                raise


# =====================================================
# MAIN FUNCTION
# =====================================================
def precompute_embeddings(parquet_path, out_dir, model_name, shard_size, batch_size, device):
    os.makedirs(out_dir, exist_ok=True)

    # 1️⃣ Load model
    print(f"🚀 Loading model: {model_name} on {device}")
    model = SentenceTransformer(model_name, device=device)
    if device == "cuda":
        model = model.half()
        print(f"💡 Using FP16 mixed precision for VRAM efficiency.")

    embed_dim = model.get_sentence_embedding_dimension()
    print(f"✅ Model loaded — embedding dim: {embed_dim}")
    r_used, r_tot, v_used, v_tot = get_mem_usage()
    print(f"🧠 RAM: {r_used:.1f}/{r_tot:.1f} GB | VRAM: {v_used:.2f}/{v_tot:.2f} GB")

    # 2️⃣ Connect to Parquet
    if not parquet_path.exists():
        raise FileNotFoundError(f"❌ Parquet not found: {parquet_path}")
    con = duckdb.connect()

    total_docs = con.execute(f"SELECT COUNT(*) FROM parquet_scan('{parquet_path}')").fetchone()[0]
    num_shards = math.ceil(total_docs / shard_size)
    print(f"📦 Total: {total_docs:,} docs → {num_shards} shards (~{shard_size:,} each)\n")

    start_time = time.time()
    processed = 0

    # 3️⃣ Resume — skip completed shards
    for shard_idx in range(num_shards):
        emb_file = out_dir / f"embeddings_{shard_idx:04d}.npy"
        meta_file = out_dir / f"metadata_{shard_idx:04d}.pkl"
        if emb_file.exists() and meta_file.exists():
            processed += shard_size
            continue

        offset = shard_idx * shard_size
        print(f"\n🔹 Shard {shard_idx+1}/{num_shards} | Offset: {offset:,}")
        r_used, r_tot, v_used, v_tot = get_mem_usage()
        print(f"   🧠 Memory → RAM: {r_used:.1f}/{r_tot:.1f} GB | VRAM: {v_used:.2f}/{v_tot:.2f} GB")

        rows = con.execute(f"""
            SELECT display_key, publication_date, title, abstract,
                   applicants, inventors, legal_status, url,
                   cites_patent_count, cited_by_patent_count, simple_family_size
            FROM parquet_scan('{parquet_path}')
            LIMIT {shard_size} OFFSET {offset}
        """).fetchdf()

        # 4️⃣ Prepare text and metadata
        texts, metas = [], []
        for i, row in tqdm(rows.iterrows(), total=len(rows), desc="   🧾 Preparing text"):
            title = str(row["title"] or "").strip()
            abstract = str(row["abstract"] or "").strip()
            applicants = str(row["applicants"] or "").strip()

            # For BGE-M3 / E5 compatibility
            if "bge" in model_name.lower():
                text = f"Title: {title} | Abstract: {abstract} | Applicants: {applicants}"
            else:
                text = f"passage: {title}. {abstract} Applicants: {applicants}"

            texts.append(text)

            metas.append({
                "display_key": row["display_key"],
                "title": title,
                "abstract": abstract,
                "applicants": applicants,
                "inventors": row["inventors"],
                "publication_date": row["publication_date"],
                "legal_status": row["legal_status"],
                "url": row["url"],
                "cites": row["cites_patent_count"],
                "cited_by": row["cited_by_patent_count"],
                "family_size": row["simple_family_size"],
                "shard": shard_idx
            })

        print(f"\n⚙️ Encoding {len(texts):,} docs (batch={batch_size}) ...")
        shard_start = time.time()

        embeddings = safe_encode(model, texts, batch_size, device)

        shard_time = time.time() - shard_start
        speed = len(texts) / shard_time
        remaining = (total_docs - processed - len(texts)) / speed / 3600
        print(f"✅ Encoded {len(texts):,} in {shard_time/60:.2f} min "
              f"({speed:.1f} docs/s) | ⏱ ETA ≈ {remaining:.2f} hr remaining")

        # 5️⃣ Save safely
        safe_save_numpy(emb_file, embeddings)
        safe_save_pickle(meta_file, metas)

        processed += len(texts)
        total_elapsed = time.time() - start_time
        avg_speed = processed / total_elapsed
        print(f"💾 Saved shard {shard_idx:04d} | Total processed: {processed:,}/{total_docs:,} "
              f"({avg_speed:.1f} docs/s overall)")

        if device == "cuda":
            torch.cuda.empty_cache()

    con.close()
    print(f"\n🎉 Done! All embeddings generated in {out_dir}")
    total_time = (time.time() - start_time) / 3600
    print(f"🕒 Total time: {total_time:.2f} hours")
# =====================================================
# RUN
# =====================================================
if __name__ == "__main__":
    precompute_embeddings(
        parquet_path=PARQUET_PATH,
        out_dir=OUT_DIR,
        model_name=MODEL_NAME,
        shard_size=SHARD_SIZE,
        batch_size=BATCH_SIZE,
        device=DEVICE
    )