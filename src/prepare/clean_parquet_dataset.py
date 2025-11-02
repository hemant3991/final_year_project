#!/usr/bin/env python3
"""
clean_parquet_dataset.py — Phase 1.3
-------------------------------------
Cleans verified patent dataset for final embedding and indexing.

✔ Removes duplicates (by display_key)
✔ Drops rows missing applicants or inventors
✔ Removes CPC Classifications column (too verbose)
✔ Re-checks integrity and saves final clean Parquet
"""

import pandas as pd
import duckdb
from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================
INPUT_PARQUET = Path("data/processed/patents_clean_master.parquet")
OUTPUT_PARQUET = Path("data/processed/patents_clean_final.parquet")

# =====================================================
# CLEANING STEPS
# =====================================================
def clean_patent_dataset(input_path: Path, output_path: Path):
    print(f"\n🧹 Cleaning dataset: {input_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"❌ File not found: {input_path}")

    # Step 1. Load using pandas (DuckDB can be used for large files)
    df = pd.read_parquet(input_path)
    print(f"📦 Loaded {len(df):,} rows.")

    # Step 2. Drop rows with missing applicants or inventors
    df = df.dropna(subset=["applicants", "inventors"])
    df = df[df["applicants"].str.strip() != ""]
    df = df[df["inventors"].str.strip() != ""]
    print(f"🧾 After removing missing applicants/inventors: {len(df):,} rows remain.")

    # Step 3. Remove duplicates based on display_key
    before_dupes = len(df)
    df = df.drop_duplicates(subset=["display_key"], keep="first")
    print(f"🧩 Removed {before_dupes - len(df):,} duplicate rows based on display_key.")

    # Step 4. Drop CPC Classifications column
    if "cpc_classifications" in df.columns:
        df = df.drop(columns=["cpc_classifications"])
        print("🧺 Dropped column: cpc_classifications")

    # Step 5. Save final cleaned Parquet file (ZSTD compression)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="zstd", index=False)
    print(f"✅ Cleaned dataset saved → {output_path.resolve()}")

    # Step 6. Verify counts using DuckDB
    con = duckdb.connect()
    total_rows = con.execute(f"SELECT COUNT(*) FROM '{output_path}'").fetchone()[0]
    print(f"📊 Final row count: {total_rows:,}")
    schema = con.execute(f"DESCRIBE SELECT * FROM '{output_path}' LIMIT 1;").fetchdf()
    print("\n📄 Final Schema:")
    print(schema)
    con.close()

    print("\n🎯 Dataset cleaning completed successfully!")


# =====================================================
# MAIN
# =====================================================
if __name__ == "__main__":
    clean_patent_dataset(INPUT_PARQUET, OUTPUT_PARQUET)
