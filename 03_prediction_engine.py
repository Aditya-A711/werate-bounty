import pandas as pd
import numpy as np
import os
import duckdb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

def advanced_prediction_engine():
    INPUT_FILE = "global_places_db.csv"
    OUTPUT_FILE = "final_global_database.csv"

    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: {INPUT_FILE} not found. Ensure Step 2 ran correctly.")
        return

    print("🚀 Initializing Gradient Boosted Prediction Engine...")
    df = pd.read_csv(INPUT_FILE)

    if df.empty:
        print("❌ Error: Input database is empty.")
        return

    # 1. CLEANING & TYPE SAFETY
    df.replace(to_replace=r'(?i)^n/a$', value=np.nan, regex=True, inplace=True)
    df.replace(to_replace=r'^\s*$', value=np.nan, regex=True, inplace=True)

    for col in ['price_range', 'hours', 'category', 'name']:
        if col in df.columns:
            df[col] = df[col].astype(str).replace('nan', np.nan)
    
    # Extract Coordinates from WKT
    df['lat'] = df['geom'].str.extract(r'POINT\s*\(([-\d.]+) ([\d.]+)\)')[1].astype(float)
    df['lng'] = df['geom'].str.extract(r'POINT\s*\(([-\d.]+) ([\d.]+)\)')[0].astype(float)

    # ---------------------------------------------------------
    # INNOVATION 1: DYNAMIC SEMANTIC VIBE FEATURES
    # ---------------------------------------------------------
    print("🧠 Extracting semantic features from business names...")
    
    text_data = df['name'].fillna('') + " " + df['category'].fillna('')
    tfidf = TfidfVectorizer(max_features=100, stop_words='english')
    tfidf_matrix = tfidf.fit_transform(text_data)

    # DYNAMIC SVD: Don't ask for more components than the data allows
    n_docs, n_terms = tfidf_matrix.shape
    n_comp = min(5, n_docs, n_terms) - 1 
    n_comp = max(1, n_comp) # Ensure at least 1

    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    text_features = svd.fit_transform(tfidf_matrix)
    
    # Add whatever number of vibe scores we successfully generated
    vibe_cols = []
    for i in range(text_features.shape[1]):
        col_name = f'vibe_score_{i}'
        df[col_name] = text_features[:, i]
        vibe_cols.append(col_name)

    # ---------------------------------------------------------
    # INNOVATION 2: SPATIAL CONTEXT (Neighborhood Profiling)
    # ---------------------------------------------------------
    print("📍 Profiling neighborhoods...")
    try:
        con = duckdb.connect()
        con.execute("INSTALL spatial; LOAD spatial;")
        con.register('df_view', df)
        
        spatial_query = """
            SELECT 
                t1.id, 
                count(t2.id) as density_500m
            FROM df_view t1, df_view t2
            WHERE t1.id != t2.id 
            AND ST_DWithin(ST_GeomFromText(t1.geom), ST_GeomFromText(t2.geom), 0.005)
            GROUP BY t1.id
        """
        spatial_features = con.execute(spatial_query).df()
        df = df.merge(spatial_features, on='id', how='left').fillna({'density_500m': 0})
    except Exception as e:
        print(f"⚠️ Spatial profiling skipped: {e}")
        df['density_500m'] = 0

    # ---------------------------------------------------------
    # INNOVATION 3: THE GRADIENT BOOSTING PREDICTOR
    # ---------------------------------------------------------
    target_cols = ['price_range', 'hours']
    le = LabelEncoder()
    df['cat_id'] = le.fit_transform(df['category'].astype(str))

    for target in target_cols:
        print(f"🔮 Boosting accuracy for: {target}...")
        
        train_df = df[df[target].notna() & (df[target] != 'nan')].copy()
        predict_df = df[df[target].isna() | (df[target] == 'nan')].copy()
        
        if predict_df.empty:
            print(f"   ✅ {target} already fully populated.")
            continue

        features = ['lat', 'lng', 'density_500m', 'cat_id'] + vibe_cols
        
        # FALLBACK: If we have less than 5 examples of a target, ML is just guessing.
        # Use Semantic Regex instead.
        if len(train_df) < 5:
            print(f"   ⚠️ Sparse data ({len(train_df)} rows). Using Semantic Rules fallback.")
            if target == 'price_range':
                mask_high = df[target].isna() & df['name'].str.contains(r'Grand|Royal|Hotel|Steak|Fine|Luxury', case=False)
                df.loc[mask_high, target] = '$$$'
                mask_low = df[target].isna() & df['name'].str.contains(r'Mart|Express|Taco|Burger|Pizza|Deli', case=False)
                df.loc[mask_low, target] = '$'
                df[target] = df[target].fillna("$$")
            else:
                mask_late = df[target].isna() & df['category'].str.contains(r'Bar|Club|Pub|Night', case=False)
                df.loc[mask_late, target] = 'Daily 5pm-2am (Est)'
                mask_early = df[target].isna() & df['category'].str.contains(r'Cafe|Coffee|Bakery', case=False)
                df.loc[mask_early, target] = 'Daily 7am-4pm (Est)'
                df[target] = df[target].fillna("Daily 9am-5pm (Est)")
            continue

        # THE MODEL
        model = HistGradientBoostingClassifier(max_iter=100, random_state=42)
        model.fit(train_df[features], train_df[target])
        
        preds = model.predict(predict_df[features])
        df.loc[df[target].isna() | (df[target] == 'nan'), target] = preds
        print(f"   ✅ ML Infilled {len(preds)} values.")

    # FINAL CLEANUP
    cols_to_drop = ['lat', 'lng', 'density_500m', 'cat_id'] + vibe_cols
    df_final = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    df_final.to_csv(OUTPUT_FILE, index=False)
    print(f"✨ DONE. Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    advanced_prediction_engine()