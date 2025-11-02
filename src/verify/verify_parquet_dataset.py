#!/usr/bin/env python3
"""
verify_parquet_dataset.py — Phase 1.2
-------------------------------------
Verifies that the merged and cleaned patent dataset is valid before embedding.

✔ Checks schema, row count, null values, duplicates
✔ Displays descriptive statistics
✔ Saves first 5000 human-readable records (with all fields) to TXT for inspection
"""

import duckdb
import pandas as pd
from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================
PARQUET_PATH = Path("data/processed/patents_clean_final.parquet")
OUTPUT_TXT_PATH = Path("data/processed/sample_patents_preview.txt")

# =====================================================
# STEP 1 — Basic File & Schema Check
# =====================================================
def verify_dataset(parquet_path: Path):
    print("\n🔍 Verifying Parquet dataset integrity...")

    if not parquet_path.exists():
        raise FileNotFoundError(f"❌ Parquet file not found at: {parquet_path}")

    con = duckdb.connect()

    # Get schema
    schema = con.execute(f"DESCRIBE SELECT * FROM '{parquet_path}' LIMIT 1;").fetchdf()
    print("\n📄 Schema Overview:")
    print(schema)

    # Row count
    total_rows = con.execute(f"SELECT COUNT(*) FROM '{parquet_path}'").fetchone()[0]
    print(f"\n📊 Total rows in dataset: {total_rows:,}")

    # Null counts
    print("\n🧮 Null value counts:")
    null_checks = []
    for col in schema["column_name"]:
        col_type = schema.loc[schema["column_name"] == col, "column_type"].iloc[0]
        if col_type == "VARCHAR":
            null_checks.append(f"SUM(CASE WHEN {col} IS NULL OR {col} = '' THEN 1 ELSE 0 END) AS {col}")
        else:
            null_checks.append(f"SUM(CASE WHEN {col} IS NULL THEN 1 ELSE 0 END) AS {col}")

    nulls = con.execute(
        f"SELECT {', '.join(null_checks)} FROM '{parquet_path}'"
    ).fetchdf().T
    nulls.columns = ["null_count"]
    print(nulls)

    # Duplicate display_key count
    dupes = con.execute(
        f"SELECT COUNT(*) FROM (SELECT display_key, COUNT(*) c FROM '{parquet_path}' GROUP BY display_key HAVING c > 1)"
    ).fetchone()[0]
    print(f"\n⚠️ Duplicate display_key count: {dupes:,}")

    # Text length stats
    print("\n🧾 Example stats (title/abstract length):")
    stats = con.execute(
        f"""
        SELECT 
            AVG(LENGTH(title)) AS avg_title_len,
            AVG(LENGTH(abstract)) AS avg_abstract_len,
            MIN(LENGTH(title)) AS min_title_len,
            MAX(LENGTH(title)) AS max_title_len
        FROM '{parquet_path}';
        """
    ).fetchdf()
    print(stats)

    con.close()
    print("\n✅ Verification completed successfully!")

# =====================================================
# STEP 2 — Export Full Preview Sample
# =====================================================
def export_sample(parquet_path: Path, output_txt: Path, sample_size: int = 5000):
    print(f"\n✏️ Exporting first {sample_size} records to TXT preview...")

    df = pd.read_parquet(parquet_path)
    sample = df.head(sample_size)

    lines = []
    for i, row in sample.iterrows():
        record = (
            f"#{i+1}\n"
            f"Display Key: {row.get('display_key', '')}\n"
            f"Jurisdiction: {row.get('jurisdiction', '')}\n"
            f"Publication Date: {row.get('publication_date', '')}\n"
            f"Title: {row.get('title', '')}\n"
            f"Abstract: {row.get('abstract', '')}\n"
            f"Applicants: {row.get('applicants', '')}\n"
            f"Inventors: {row.get('inventors', '')}\n"
            f"Legal Status: {row.get('legal_status', '')}\n"
            f"URL: {row.get('url', '')}\n"
            f"Cites Patent Count: {row.get('cites_patent_count', '')}\n"
            f"Cited By Patent Count: {row.get('cited_by_patent_count', '')}\n"
            f"Simple Family Size: {row.get('simple_family_size', '')}\n"
            f"{'-'*120}\n"
        )
        lines.append(record)

    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_txt.write_text("\n".join(lines), encoding="utf-8")
    print(f"✅ Preview saved to: {output_txt.resolve()}")

# =====================================================
# MAIN
# =====================================================
if __name__ == "__main__":
    verify_dataset(PARQUET_PATH)
    export_sample(PARQUET_PATH, OUTPUT_TXT_PATH, sample_size=5000)
    print("\n🎯 All done — dataset verified and full sample ready.")
