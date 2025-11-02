import os
import duckdb
from pathlib import Path

# ---------------- CONFIG ----------------
# The full, cleaned Parquet file created in the previous step
FULL_PARQUET_PATH = "data/processed/patents_clean_master.parquet" 

# Output file for the smaller, test dataset (approx. 250,000 rows)
TEST_PARQUET_PATH = "data/processed/patents_test_250k.parquet" 

SAMPLE_SIZE = 250_000 
# ----------------------------------------

def sample_parquet_for_testing(full_path, test_path, sample_size):
    """
    Connects to the full Parquet dataset and efficiently samples N records 
    to create a dedicated test file.
    """
    print(f"🔄 Starting sampling process from {full_path}...")
    
    if not Path(full_path).exists():
        raise FileNotFoundError(f"FATAL: Full Parquet file not found at {full_path}. Please run Phase 1.0 (Final Corrected Script) first.")
        
    con = duckdb.connect() # In-memory connection for fast operation
    
    # 1. Get total row count
    total_rows = con.execute(f"SELECT COUNT(*) FROM parquet_scan('{full_path}')").fetchone()[0]
    print(f"📊 Total available clean rows: {total_rows:,}")

    if total_rows < sample_size:
        print(f"⚠️ Warning: Requested sample size ({sample_size}) is greater than total rows. Using all rows.")
        sample_size = total_rows

    # 2. Define the sampling query
    # DuckDB's TABLESAMPLE BERNOULLI is a highly optimized, single-pass random sampler.
    # We target approximately the required sample size.
    sample_percentage = (sample_size / total_rows) * 100
    
    print(f"🔬 Sampling {sample_size:,} records (approx. {sample_percentage:.2f}%)...")
    
    sample_query = f"""
    SELECT * FROM (
        SELECT *, ROW_NUMBER() OVER (ORDER BY RANDOM()) as rn 
        FROM parquet_scan('{full_path}')
    ) subq 
    WHERE rn <= {sample_size}
    """
    
    # 3. Copy the sampled data directly to the new Parquet file
    copy_sql = f"""
    COPY ({sample_query}) 
    TO '{test_path}' 
    (FORMAT PARQUET, OVERWRITE TRUE, COMPRESSION 'ZSTD');
    """
    
    con.execute(copy_sql)
    
    # 4. Final verification of the test file count
    final_count = con.execute(f"SELECT COUNT(*) FROM parquet_scan('{test_path}')").fetchone()[0]

    print(f"\n✅ Sampling Complete.")
    print(f"📊 Actual test set size: {final_count:,} rows (Target: {sample_size:,})")
    print(f"📂 Test Parquet file saved to: {test_path}")

    con.close()

if __name__ == "__main__":
    os.makedirs(Path("data/processed"), exist_ok=True)
    sample_parquet_for_testing(FULL_PARQUET_PATH, TEST_PARQUET_PATH, SAMPLE_SIZE)