import pandas as pd
import sqlite3
import hashlib
import os
import glob
import zipfile
from datetime import datetime

#dataset from kaggle.com/datasets/lokeshparab/amazon-products-dataset
KAGGLE_DATASET = "lokeshparab/amazon-products-dataset"

KAGGLE_DIR   = "kaggle_data"       
SCRAPED_CSV  = "scraped_prices.csv" 
DB_PATH      = "pricing.db"         
TABLE_NAME   = "products"

COLUMN_MAP = {
    #title
    "name":          "title",
    "product_name":  "title",
    "product_title": "title",
    #price
    "actual_price":        "price",
    "discounted_price":    "price",
    "selling_price":       "price",
    "price":               "price",
    #rating
    "rating":        "rating",
    "star_rating":   "rating",
    #review count
    "no_of_ratings":     "review_count",
    "rating_count":      "review_count",
    "number_of_ratings": "review_count",
    "reviews":           "review_count",
    #category
    "category":      "category",
    "main_category": "category",
    "sub_category":  "category",
}

REQUIRED_COLS = {"title", "price"} 

def make_product_id(title: str) -> str:
    return hashlib.md5(str(title).encode()).hexdigest()[:12]


def clean_price(val) -> float | None:
    """Handle '₹1,999', '$29.99', '1999.0', etc."""
    try:
        cleaned = str(val).replace("₹", "").replace("$", "").replace(",", "").strip()
        return float(cleaned)
    except (ValueError, TypeError):
        return None


def clean_rating(val) -> float | None:
    try:
        return float(str(val).split()[0])
    except (ValueError, TypeError, IndexError):
        return None


def clean_review_count(val) -> int | None:
    try:
        cleaned = str(val).replace(",", "").replace("(", "").replace(")", "").strip()
        return int(float(cleaned))
    except (ValueError, TypeError):
        return None


def standardise_df(df: pd.DataFrame, source_file: str) -> pd.DataFrame:
    """Rename columns, clean values, add missing standard cols."""
    df.columns = [c.lower().strip() for c in df.columns]

    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})

    df = df.loc[:, ~df.columns.duplicated(keep="first")]

    for col in REQUIRED_COLS:
        if col not in df.columns:
            print(f"  [!] Required column '{col}' not found in {source_file}. Skipping file.")
            return pd.DataFrame()
        df = df.dropna(subset=[col])

    df["price"] = df["price"].apply(clean_price)
    if "rating" in df.columns:
        df["rating"] = df["rating"].apply(clean_rating)
    if "review_count" in df.columns:
        df["review_count"] = df["review_count"].apply(clean_review_count)

    if "category" not in df.columns:
        df["category"] = "unknown"
    if "stock_status" not in df.columns:
        df["stock_status"] = "unknown"
    if "rating" not in df.columns:
        df["rating"] = None
    if "review_count" not in df.columns:
        df["review_count"] = None

    df["product_id"] = df["title"].apply(make_product_id)
    df["source"]     = "kaggle"
    df["timestamp"]  = datetime.utcnow().isoformat()

    keep = ["product_id", "title", "price", "rating", "review_count",
            "stock_status", "category", "source", "timestamp"]
    df = df[[c for c in keep if c in df.columns]]
    df = df.dropna(subset=["price"])

    return df


def download_kaggle_dataset(dataset: str, dest_dir: str) -> list[str]:
    try:
        import kaggle  
    except ImportError:
        print("[!] kaggle package not found. Run: pip install kaggle")
        return []

    os.makedirs(dest_dir, exist_ok=True)

    existing = glob.glob(os.path.join(dest_dir, "*.csv"))
    if existing:
        print(f"[*] Kaggle data already present in '{dest_dir}/' — skipping download.")
        print(f"    Delete the folder to re-download.")
        return existing

    print(f"[*] Downloading Kaggle dataset: {dataset}")
    try:
        import kaggle as kg
        kg.api.authenticate()
        kg.api.dataset_download_files(dataset, path=dest_dir, unzip=True)
        print(f"    Download complete.")
    except Exception as e:
        print(f"[!] Kaggle API error: {e}")
        print("    Make sure kaggle.json is set up correctly.")
        print("    See: https://www.kaggle.com/docs/api#authentication")
        return []

    for zpath in glob.glob(os.path.join(dest_dir, "*.zip")):
        print(f"    Extracting {zpath}...")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(dest_dir)
        os.remove(zpath)

    csv_files = glob.glob(os.path.join(dest_dir, "*.csv"))
    print(f"    Found {len(csv_files)} CSV file(s): {[os.path.basename(f) for f in csv_files]}")
    return csv_files


def main():
    all_frames = []

    csv_files = download_kaggle_dataset(KAGGLE_DATASET, KAGGLE_DIR)
    if not csv_files:
        print(f"[!] No CSVs available. Check Kaggle API setup or download manually.")
        print(f"    https://www.kaggle.com/datasets/{KAGGLE_DATASET}")
    else:
        for path in csv_files:
            print(f"[*] Loading Kaggle file: {path}")
            try:
                raw = pd.read_csv(path, low_memory=False)
                print(f"    Columns: {list(raw.columns)}")
                df = standardise_df(raw, path)
                if not df.empty:
                    all_frames.append(df)
                    print(f"    -> {len(df)} usable rows")
            except Exception as e:
                print(f"    [!] Error reading {path}: {e}")

    if os.path.exists(SCRAPED_CSV):
        print(f"\n[*] Loading scraped data: {SCRAPED_CSV}")
        scraped = pd.read_csv(SCRAPED_CSV)
        print(f"    -> {len(scraped)} rows")
        all_frames.append(scraped)
    else:
        print(f"\n[!] No scraped data found at '{SCRAPED_CSV}'. Run section1_scraper.py first.")

    if not all_frames:
        print("\n[!] No data loaded. Exiting.")
        return

    combined = pd.concat(all_frames, ignore_index=True)
    before   = len(combined)

    combined = combined.sort_values("source", ascending=False)  
    combined = combined.drop_duplicates(subset=["product_id"], keep="first")
    after    = len(combined)
    print(f"\n[+] Combined: {before} rows → {after} after dedup")

    print("\n── Data quality ──────────────────────────────────")
    print(f"  Rows with price:        {combined['price'].notna().sum()}")
    print(f"  Rows with rating:       {combined['rating'].notna().sum()}")
    print(f"  Rows with review_count: {combined['review_count'].notna().sum()}")
    print(f"  Categories: {combined['category'].nunique()}")
    print(f"  Sources:    {combined['source'].value_counts().to_dict()}")
    print(f"  Price range: ₹{combined['price'].min():,.0f} – ₹{combined['price'].max():,.0f}")
    print("──────────────────────────────────────────────────")

    conn = sqlite3.connect(DB_PATH)
    combined.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)
    conn.close()
    print(f"\n[+] Written to '{DB_PATH}' → table '{TABLE_NAME}'")
    print(f"    Total rows in DB: {after}")


if __name__ == "__main__":
    main()