import pandas as pd
import numpy as np
import os

RESULTS_DIR = "results"
EXPORT_DIR  = os.path.join(RESULTS_DIR, "tableau_exports")
os.makedirs(EXPORT_DIR, exist_ok=True)

def load(filename: str) -> pd.DataFrame:
    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(path):
        print(f"  [!] Missing: {path} — skipping")
        return pd.DataFrame()
    df = pd.read_csv(path)
    print(f"  Loaded {filename}: {len(df)} rows")
    return df

#KPI summary
def export_kpi(features: pd.DataFrame) -> None:
    if features.empty:
        return

    kpi = pd.DataFrame([{
        "total_products":    features["product_id"].nunique(),
        "avg_price":         round(features["price"].mean(), 2),
        "avg_rating":        round(features["rating"].mean(), 2),
        "avg_discount_pct":  round(features["discount_pct"].mean(), 2),
        "avg_review_count":  round(features["review_count"].mean(), 0),
        "categories":        features["category"].nunique(),
        "pct_in_stock":      round(
            (features["stock_status"] == "in_stock").mean() * 100, 1
        ) if "stock_status" in features.columns else None,
    }])

    path = os.path.join(EXPORT_DIR, "kpi_summary.csv")
    kpi.to_csv(path, index=False)
    print(f"  -> {path}")


#Price by category
def export_price_by_category(features: pd.DataFrame) -> None:
    if features.empty:
        return

    cat = features.groupby("category").agg(
        avg_price         = ("price", "mean"),
        median_price      = ("price", "median"),
        min_price         = ("price", "min"),
        max_price         = ("price", "max"),
        avg_rating        = ("rating", "mean"),
        avg_review_count  = ("review_count", "mean"),
        avg_discount_pct  = ("discount_pct", "mean"),
        product_count     = ("product_id", "nunique"),
    ).reset_index().round(2)

    cat["overall_avg_price"] = round(features["price"].mean(), 2)
    cat["price_vs_overall"]  = round(
        (cat["avg_price"] - cat["overall_avg_price"]) / cat["overall_avg_price"] * 100, 1
    )

    path = os.path.join(EXPORT_DIR, "price_by_category.csv")
    cat.to_csv(path, index=False)
    print(f"  -> {path}")


#SHAP pivoted
def export_shap_pivoted(shap_df: pd.DataFrame) -> None:
    if shap_df.empty:
        return

    meta_cols = {
        "top_3_drivers", "product_id", "title", "category",
        "price", "price_vs_cat_avg", "pricing_signal"
    }
    feature_cols = [c for c in shap_df.columns if c not in meta_cols]

    if not feature_cols:
        print("  [!] No SHAP feature columns found to pivot")
        return

    id_cols  = ["product_id", "title", "category", "price",
                 "price_vs_cat_avg", "pricing_signal"]
    id_cols  = [c for c in id_cols if c in shap_df.columns]

    long_df  = shap_df[id_cols + feature_cols].melt(
        id_vars    = id_cols,
        value_vars = feature_cols,
        var_name   = "feature",
        value_name = "shap_value",
    )

    FEATURE_LABELS = {
        "price":              "Listed price",
        "original_price":     "Original (MRP) price",
        "discount_pct":       "Discount %",
        "rating":             "Star rating",
        "review_count":       "Review count",
        "cat_avg_price":      "Category avg price",
        "cat_avg_reviews":    "Category avg reviews",
        "cat_avg_rating":     "Category avg rating",
        "cat_price_stddev":   "Category price volatility",
        "value_score":        "Value score (rating/price)",
        "review_intensity":   "Review intensity vs category",
        "price_position":     "Price position in category",
        "is_in_stock":        "In stock",
        "is_live_price":      "Live scraped price",
        "category_encoded":   "Category (encoded)",
    }
    long_df["feature_label"] = long_df["feature"].map(FEATURE_LABELS).fillna(long_df["feature"])

    long_df["shap_direction"] = long_df["shap_value"].apply(
        lambda v: "Increases price" if v > 0 else "Decreases price"
    )
    long_df["shap_abs"] = long_df["shap_value"].abs().round(4)
    long_df["shap_value"] = long_df["shap_value"].round(4)

    long_df["price_deviation_pct"] = (long_df["price_vs_cat_avg"] * 100).round(1)

    path = os.path.join(EXPORT_DIR, "shap_pivoted.csv")
    long_df.to_csv(path, index=False)
    print(f"  -> {path}  ({len(long_df)} rows)")


#Pricing signal scatter
def export_scatter(features: pd.DataFrame, shap_df: pd.DataFrame) -> None:
    if features.empty:
        return

    cols = ["product_id", "title", "category", "price", "price_vs_cat_avg",
            "review_intensity", "discount_pct", "rating", "review_count",
            "value_score", "price_position"]
    cols = [c for c in cols if c in features.columns]
    scatter = features[cols].copy()

    if not shap_df.empty and "pricing_signal" in shap_df.columns:
        sig = shap_df[["product_id", "pricing_signal", "top_3_drivers"]].drop_duplicates("product_id")
        scatter = scatter.merge(sig, on="product_id", how="left")

    scatter["price_deviation_pct"] = (scatter["price_vs_cat_avg"] * 100).round(1)
    scatter = scatter.round(4)

    path = os.path.join(EXPORT_DIR, "pricing_signal_scatter.csv")
    scatter.to_csv(path, index=False)
    print(f"  -> {path}")


#Drift timeline
def export_drift(drift_df: pd.DataFrame) -> None:
    if drift_df.empty:
        print("  [!] No drift events — skipping drift_timeline.csv")
        return

    drift_clean = drift_df.copy()
    drift_clean["pct_change_abs"] = drift_clean["pct_change"].abs().round(2)
    drift_clean["event_label"] = drift_clean.apply(
        lambda r: f"{r['direction'].title()} of {abs(r['pct_change']):.1f}%", axis=1
    )

    path = os.path.join(EXPORT_DIR, "drift_timeline.csv")
    drift_clean.to_csv(path, index=False)
    print(f"  -> {path}")


def main():
    print("=" * 55)
    print("  Tableau export prep")
    print("=" * 55)

    features = load("model_features.csv")
    shap_df  = load("shap_values.csv")
    drift_df = load("drift_events.csv")

    if features.empty and shap_df.empty:
        print("\nNo source files found.")
        return

    print(f"\nExporting Tableau-ready CSVs to '{EXPORT_DIR}/'")
    export_kpi(features)
    export_price_by_category(features)
    export_shap_pivoted(shap_df)
    export_scatter(features, shap_df)
    export_drift(drift_df)

    print(f"\nDone. Load files into Tableau.")

if __name__ == "__main__":
    main()