import duckdb
import time

def fetch_clean_targets():
    # 1. Setup Connection
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("SET s3_region='us-west-2';")

    print("Querying Overture Maps (Feb 2026 Release)...")

    # 2. The Query
    # - Filters OUT historic/public sites.
    # - Dedupes based on the 'root' of the website (ignoring http/www).
    query = """
    SELECT 
        id, 
        names.primary as name,
        basic_category as category,
        categories.primary as sub_cat,
        websites[1] as website,
        ST_AsText(geometry) as geom_wkt
    FROM read_parquet('s3://overturemaps-us-west-2/release/2026-01-21.0/theme=places/type=place/*', filename=true, hive_partitioning=1)
    WHERE 
        websites IS NOT NULL 
        AND bbox.xmin > -122.55 AND bbox.xmax < -122.35  -- San Francisco Test Box
        AND bbox.ymin > 37.70 AND bbox.ymax < 37.85
        
        -- FILTER 1: EXCLUDE NON-BUSINESSES
        AND basic_category NOT IN (
            'historic_site', 'landmark_and_historical_building', 
            'government', 'education', 'religious_organization', 
            'transportation', 'park', 'emergency'
        )
        AND categories.primary NOT IN (
            'school', 'library', 'fire_station', 'place_of_worship', 'post_office'
        )

    -- FILTER 2: SMART DEDUPLICATION
    -- We normalize the URL (remove http/www) and keep only the entry with the longest name
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY regexp_replace(regexp_replace(websites[1], 'https?://', ''), 'www\.', '') 
        ORDER BY length(names.primary) DESC
    ) = 1
    
    LIMIT 100;
    """

    try:
        start = time.time()
        # Execute and fetch dataframe
        df = con.execute(query).df()
        
        # Final Python-side sanity check (drop duplicates if any slipped through)
        initial_count = len(df)
        df = df.drop_duplicates(subset=['website'])
        
        df.to_csv("targets.csv", index=False)
        print(f"✅ Success! Extracted {len(df)} businesses")
        print(f"⏱️ Time taken: {round(time.time()-start, 2)}s")
        
    except Exception as e:
        print(f"❌ Failed: {e}")

if __name__ == "__main__":
    fetch_clean_targets()