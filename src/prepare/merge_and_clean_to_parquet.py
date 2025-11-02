import os
import duckdb
import glob
from pathlib import Path
from tqdm import tqdm

# ---------------- CONFIG ----------------
RAW_DIR = "data/raw"
# The output will be a single Parquet file containing all cleaned records
PARQUET_OUT_DIR = Path("data/processed") / "patents_clean_master.parquet"
# Using a temporary file for the DuckDB connection ensures stability
DUCKDB_TEMP_PATH = "data/processed/temp_import.duckdb" 
# ----------------------------------------

def merge_and_clean_to_parquet_chunked_final(raw_dir, parquet_out_dir, temp_db_path):
    """
    Sequentially processes each CSV file, selects/casts required fields, filters, 
    and appends the cleaned data to an internal DuckDB table before saving the final Parquet file.
    """
    print(f"🔄 Starting sequential, chunked merge to Parquet...")
    
    # Get all CSV files
    csv_files = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"FATAL: No CSV files found in {raw_dir}. Check directory.")
    
    print(f"🧩 Found {len(csv_files)} CSV files to process.")

    # Connect to DuckDB (using a file for stability during long operations)
    con = duckdb.connect(temp_db_path)
    
    # 1. Base Select Query Template: This assumes the input table/view 't' has string columns.
    select_query_template = """
    SELECT
        NULLIF("Display Key", '') AS display_key,
        NULLIF("Jurisdiction", '') AS jurisdiction,
        NULLIF("Publication Date", '') AS publication_date,
        NULLIF("Title", '') AS title,
        NULLIF("Abstract", '') AS abstract,
        NULLIF("Applicants", '') AS applicants,
        NULLIF("Inventors", '') AS inventors,
        NULLIF("Legal Status", '') AS legal_status,
        NULLIF("URL", '') AS url,
        -- TRY_CAST ensures safety against non-numeric strings (like empty strings)
        TRY_CAST(NULLIF("Cites Patent Count", '') AS BIGINT) AS cites_patent_count,
        TRY_CAST(NULLIF("Cited by Patent Count", '') AS BIGINT) AS cited_by_patent_count,
        TRY_CAST(NULLIF("Simple Family Size", '') AS BIGINT) AS simple_family_size,
        NULLIF("CPC Classifications", '') AS cpc_classifications
    FROM t
    -- Filtering on required non-NULL text fields before casting
    WHERE "Title" IS NOT NULL AND TRIM("Title") <> ''
      AND "Abstract" IS NOT NULL AND TRIM("Abstract") <> ''
    """

    # 2. Ensure output directory exists
    os.makedirs(parquet_out_dir.parent, exist_ok=True)
    
    total_output_rows = 0
    
    for idx, fpath in enumerate(tqdm(csv_files, desc="Writing Parquet (File-by-File)")):
        fpath_duckdb = str(Path(fpath)).replace('\\', '/')
        
        try:
            # 3. Read CSV and create a temporary view, ENFORCING ALL_VARCHAR=TRUE
            # This prevents premature type inference errors during CSV read.
            con.execute(f"""
                CREATE OR REPLACE TEMPORARY VIEW t AS 
                SELECT * FROM read_csv_auto('{fpath_duckdb}', ALL_VARCHAR=TRUE);
            """)
            
            # 4. Use the first file to CREATE the target table in the DuckDB file
            if idx == 0:
                create_table_sql = f"CREATE TABLE merged_patents AS {select_query_template}"
                con.execute(create_table_sql)
            # 5. Use subsequent files to INSERT data
            else:
                insert_sql = f"INSERT INTO merged_patents {select_query_template}"
                con.execute(insert_sql)
            
            # 6. Get count of rows processed in this file
            count_written = con.execute(f"SELECT COUNT(*) FROM ({select_query_template})").fetchone()[0]
            total_output_rows += count_written
            
        except Exception as e:
            # Drop the view to clean up for the next file
            con.execute("DROP VIEW IF EXISTS t")
            print(f"\n⚠️ Error processing {os.path.basename(fpath)}: {str(e)}")
            continue
        
        # Cleanup view for next iteration
        con.execute("DROP VIEW IF EXISTS t")


    # 7. Final Verification and Save the merged table to Parquet
    print("\n\n📊 Finalizing and saving the final Parquet file...")
    
    # Save the final merged table to a single Parquet file (ZSTD compression is key!)
    final_parquet_path = str(parquet_out_dir).replace('\\', '/')
    con.execute(f"""
    COPY merged_patents 
    TO '{final_parquet_path}' 
    (FORMAT PARQUET, COMPRESSION 'ZSTD', OVERWRITE TRUE);
    """)
    
    # Get final count for verification
    final_count = con.execute("SELECT COUNT(*) FROM merged_patents").fetchone()[0]
    
    print(f"✅ Processing complete!")
    print(f"📊 Total clean rows written: {final_count:,}")
    print(f"📂 Output saved to: {parquet_out_dir}")
    
    # Cleanup
    con.execute("DROP TABLE IF EXISTS merged_patents")
    con.close()
    if os.path.exists(temp_db_path):
        os.remove(temp_db_path)

if __name__ == "__main__":
    os.makedirs(Path("data/processed"), exist_ok=True)
    merge_and_clean_to_parquet_chunked_final(RAW_DIR, PARQUET_OUT_DIR, DUCKDB_TEMP_PATH)