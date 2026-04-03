import sqlite3
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import shap
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

try:
    import ruptures as rpt
    HAS_RUPTURES = True
except ImportError:
    print("[!] ruptures not installed. Drift detection will be skipped.")
    print("    Run: pip install ruptures")
    HAS_RUPTURES = False

DB_PATH     = "pricing.db"
TABLE       = "products"
RESULTS_DIR = "results"
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,   exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

sns.set_theme(style="whitegrid", palette="muted")
COLORS = {
    "primary":   "#4C6EF5",
    "secondary": "#F76707",
    "positive":  "#2F9E44",
    "negative":  "#E03131",
    "neutral":   "#868E96",
}

#Load data

def load_data() -> pd.DataFrame:
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(
            f"'{DB_PATH}' not found. Run kaggledata.py first."
        )

    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql_query(f"SELECT * FROM {TABLE}", conn)
    conn.close()

    print(f"[+] Loaded {len(df)} rows from '{DB_PATH}'")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    df = df.dropna(subset=["price"])
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price"])

    df["rating"]       = pd.to_numeric(df["rating"],       errors="coerce")
    df["review_count"] = pd.to_numeric(df["review_count"], errors="coerce")
    df["original_price"] = pd.to_numeric(
        df.get("original_price", df["price"]), errors="coerce"
    ).fillna(df["price"])
    df["discount_pct"] = pd.to_numeric(
        df.get("discount_pct", 0), errors="coerce"
    ).fillna(0)

    print(f"    After cleaning: {len(df)} rows")
    print(f"    Categories: {df['category'].nunique()}")
    print(f"    Price range: Rs.{df['price'].min():,.0f} – Rs.{df['price'].max():,.0f}")

    return df


#Price drift detection

def detect_drift(df: pd.DataFrame) -> pd.DataFrame:
    """
    Uses the ruptures library to detect structural breakpoints in each
    product's price time series. A breakpoint = a moment when the pricing
    strategy meaningfully shifted.
    Returns a DataFrame of detected drift events with product context.
    """
    if not HAS_RUPTURES:
        print("\nSkipping drift detection (ruptures not installed)")
        return pd.DataFrame()

    print("\nPrice drift detection (changepoint analysis)")

    multi_obs = df.groupby("product_id").filter(lambda x: len(x) >= 3)

    if multi_obs.empty:
        print("    [!] No products with 3+ observations found.")
        print("    Run the scraper over multiple days to build price history.")
        print("    Generating synthetic multi-day data for demonstration...")
        multi_obs = _synthesize_price_history(df)

    drift_events = []

    for product_id, group in multi_obs.groupby("product_id"):
        group  = group.sort_values("timestamp")
        prices = group["price"].values

        if len(prices) < 3:
            continue

        try:
            # PELT algorithm — efficient exact changepoint detection
            algo   = rpt.Pelt(model="rbf").fit(prices.reshape(-1, 1))
            breaks = algo.predict(pen=1)

            # ruptures returns end indices
            for bp in breaks[:-1]: 
                if bp == 0 or bp >= len(prices):
                    continue

                price_before = prices[bp - 1]
                price_after  = prices[bp]
                pct_change   = (price_after - price_before) / price_before * 100

                drift_events.append({
                    "product_id":    product_id,
                    "title":         group["title"].iloc[0],
                    "category":      group["category"].iloc[0],
                    "breakpoint_idx": bp,
                    "price_before":  round(price_before, 2),
                    "price_after":   round(price_after, 2),
                    "pct_change":    round(pct_change, 2),
                    "direction":     "increase" if pct_change > 0 else "decrease",
                    "timestamp":     group["timestamp"].iloc[min(bp, len(group)-1)],
                })

        except Exception:
            continue

    if not drift_events:
        print("    No drift events detected.")
        return pd.DataFrame()

    drift_df = pd.DataFrame(drift_events)
    path     = os.path.join(RESULTS_DIR, "drift_events.csv")
    drift_df.to_csv(path, index=False)

    print(f"    Detected {len(drift_df)} drift events across "
          f"{drift_df['product_id'].nunique()} products")
    print(f"    Saved to {path}")

    # Plot: distribution of price change % at drift points
    _plot_drift_distribution(drift_df)

    return drift_df


def _synthesize_price_history(df: pd.DataFrame) -> pd.DataFrame:
    sample = df.sample(min(60, len(df)), random_state=RANDOM_SEED).copy()
    frames = []
    rng    = np.random.default_rng(RANDOM_SEED)

    for _, row in sample.iterrows():
        base_price  = row["price"]
        noise_scale = base_price * 0.005   

        drop_pct     = rng.uniform(0.20, 0.35)  
        recover_pct  = rng.uniform(0.10, 0.15)   

        drop_price    = base_price * (1 - drop_pct)
        recover_price = drop_price * (1 + recover_pct)

        price_schedule = (
            [base_price]   * 5 +    
            [drop_price]   * 5 +    
            [recover_price]* 4     
        )

        for day, level in enumerate(price_schedule):
            noise     = rng.normal(0, noise_scale)
            new_price = round(max(level + noise, base_price * 0.3), 2)

            new_row              = row.copy()
            new_row["price"]     = new_price
            new_row["timestamp"] = pd.Timestamp.now() - pd.Timedelta(days=13 - day)
            frames.append(new_row)

    synth_df = pd.DataFrame(frames)
    print(f"    Generated {len(synth_df)} synthetic observations "
          f"({synth_df['product_id'].nunique()} products × 14 days)")
    return synth_df


def _plot_drift_distribution(drift_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(
        drift_df["pct_change"], bins=30,
        color=COLORS["primary"], edgecolor="white", alpha=0.85
    )
    axes[0].axvline(0, color=COLORS["negative"], linewidth=1.5, linestyle="--")
    axes[0].set_title("Distribution of price changes at drift points", fontsize=12)
    axes[0].set_xlabel("% change")
    axes[0].set_ylabel("Count")

    direction_counts = drift_df.groupby(["category", "direction"]).size().unstack(fill_value=0)
    direction_counts.plot(
        kind="bar", ax=axes[1], color=[COLORS["positive"], COLORS["negative"]],
        edgecolor="white", alpha=0.85
    )
    axes[1].set_title("Drift direction by category", fontsize=12)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Events")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(title="Direction")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "drift_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Plot saved: {path}")


#Feature engineering

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the ML feature set from raw product data.
    To show far this product's price deviates from its category mean.
    """
    print("\nFeature engineering")

    cat_stats = df.groupby("category").agg(
        cat_avg_price    = ("price", "mean"),
        cat_avg_reviews  = ("review_count", "mean"),
        cat_avg_rating   = ("rating", "mean"),
        cat_price_stddev = ("price", "std"),
        cat_product_count= ("product_id", "nunique"),
    ).reset_index()

    df = df.merge(cat_stats, on="category", how="left")

    df["price_vs_cat_avg"] = (
        (df["price"] - df["cat_avg_price"]) / df["cat_avg_price"].replace(0, np.nan)
    ).fillna(0)

    #value score (high rating + many reviews relative to price)
    df["value_score"] = (
        df["rating"].fillna(df["rating"].median()) *
        np.log1p(df["review_count"].fillna(0)) /
        df["price"].replace(0, np.nan)
    ).fillna(0)

    #review intensity (reviews relative to category average)
    df["review_intensity"] = (
        df["review_count"].fillna(0) /
        df["cat_avg_reviews"].replace(0, np.nan)
    ).fillna(1.0)

    #price position within category range
    cat_range = df.groupby("category")["price"].agg(["min", "max"]).reset_index()
    cat_range.columns = ["category", "cat_min_price", "cat_max_price"]
    df = df.merge(cat_range, on="category", how="left")
    df["price_position"] = (
        (df["price"] - df["cat_min_price"]) /
        (df["cat_max_price"] - df["cat_min_price"]).replace(0, np.nan)
    ).fillna(0.5).clip(0, 1)

    #stock signal (binary)
    df["is_in_stock"] = (df["stock_status"] == "in_stock").astype(int)

    #source signal (scraped = live price, kaggle = historical)
    df["is_live_price"] = df["source"].str.contains("scrape", na=False).astype(int)

    #Encode category as integer
    le = LabelEncoder()
    df["category_encoded"] = le.fit_transform(df["category"].astype(str))

    #Fill remaining NAs
    df["rating"]       = df["rating"].fillna(df["rating"].median())
    df["review_count"] = df["review_count"].fillna(0)
    df["discount_pct"] = df.get("discount_pct", pd.Series(0)).fillna(0)

    feature_cols = [
        "price", "original_price", "discount_pct",
        "rating", "review_count",
        "cat_avg_price", "cat_avg_reviews", "cat_avg_rating", "cat_price_stddev",
        "value_score", "review_intensity", "price_position",
        "is_in_stock", "is_live_price", "category_encoded",
    ]

    feature_cols = [c for c in feature_cols if c in df.columns]

    print(f"    Features built: {len(feature_cols)}")
    print(f"    Target: price_vs_cat_avg (normalised price deviation)")

    path = os.path.join(RESULTS_DIR, "model_features.csv")
    df[["product_id", "title", "category", "price", "price_vs_cat_avg"] + feature_cols].to_csv(
        path, index=False
    )
    print(f"    Saved to {path}")

    return df, feature_cols


#Regression model 

def train_model(df: pd.DataFrame, feature_cols: list[str]):
    """
    GradientBoostingRegressor to predict price_vs_cat_avg.
    This is chosen over linear regression because:
      - handles non-linear pricing interactions (discount × review spike)
      - robust to outliers (luxury items skew price distributions)
      - SHAP values are well-defined and additive for tree ensembles
    """
    print("\nTraining regression model")

    X = df[feature_cols].fillna(0)
    y = df["price_vs_cat_avg"]

    mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[mask], y[mask]

    if len(X) < 10:
        print("    [!] Not enough data to train. Need at least 10 rows.")
        return None, None, None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )

    model = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        random_state=RANDOM_SEED,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae    = mean_absolute_error(y_test, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
    r2     = r2_score(y_test, y_pred)

    print(f"    MAE:  {mae:.4f}")
    print(f"    RMSE: {rmse:.4f}")
    print(f"    R²:   {r2:.4f}")

    perf = pd.DataFrame([{"MAE": mae, "RMSE": rmse, "R2": r2}])
    perf.to_csv(os.path.join(RESULTS_DIR, "model_performance.csv"), index=False)

    _plot_feature_importance(model, feature_cols)

    return model, X, y


def _plot_feature_importance(model, feature_cols: list[str]) -> None:
    importances = pd.Series(model.feature_importances_, index=feature_cols)
    importances = importances.sort_values(ascending=True).tail(12)

    fig, ax = plt.subplots(figsize=(8, 5))
    importances.plot(kind="barh", ax=ax, color=COLORS["primary"], edgecolor="white")
    ax.set_title("Feature importance (gradient boosting)", fontsize=12)
    ax.set_xlabel("Importance score")
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Plot saved: {path}")

#SHAP explainability 

def explain_with_shap(model, X: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """
    SHAP (SHapley Additive exPlanations) assigns each feature a contribution
    score per prediction.
    """
    print("\nSHAP explainability")

    X_clean = X.fillna(0)
    X_clean = X_clean[np.isfinite(X_clean).all(axis=1)]

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_clean)

    shap_df = pd.DataFrame(shap_values, columns=X_clean.columns, index=X_clean.index)

    def top_drivers(row):
        sorted_vals = row.abs().sort_values(ascending=False)
        drivers     = []
        for feat in sorted_vals.index[:3]:
            direction = "increases" if row[feat] > 0 else "decreases"
            drivers.append(f"{feat} ({direction}, {row[feat]:+.3f})")
        return " | ".join(drivers)

    shap_df["top_3_drivers"]   = shap_df.apply(top_drivers, axis=1)
    shap_df["product_id"]      = df.loc[X_clean.index, "product_id"].values
    shap_df["title"]           = df.loc[X_clean.index, "title"].values
    shap_df["category"]        = df.loc[X_clean.index, "category"].values
    shap_df["price"]           = df.loc[X_clean.index, "price"].values
    shap_df["price_vs_cat_avg"]= df.loc[X_clean.index, "price_vs_cat_avg"].values

    def pricing_signal(row):
        dev = row["price_vs_cat_avg"]
        ri  = df.loc[row.name, "review_intensity"] if row.name in df.index else 1.0
        if dev < -0.05 and ri > 1.2:
            return "HIGH_DEMAND_LOW_PRICE"
        elif dev > 0.05 and ri > 1.2:
            return "HIGH_DEMAND_PREMIUM"
        elif dev < -0.05 and ri <= 1.0:
            return "LOW_DEMAND_DISCOUNT"
        else:
            return "STANDARD"

    shap_df["pricing_signal"] = shap_df.apply(pricing_signal, axis=1)

    path = os.path.join(RESULTS_DIR, "shap_values.csv")
    shap_df.to_csv(path, index=False)
    print(f"    SHAP values computed for {len(shap_df)} products")
    print(f"    Saved to {path}")

    _plot_shap_summary(shap_values, X_clean)
    _plot_shap_by_signal(shap_df)

    print("\n    SHAP explanations for first 3 products:")
    for _, row in shap_df.head(3).iterrows():
        print(f"      '{row['title'][:55]}...'")
        print(f"        Signal:  {row['pricing_signal']}")
        print(f"        Drivers: {row['top_3_drivers']}")
        print()

    return shap_df


def _plot_shap_summary(shap_values, X_clean: pd.DataFrame) -> None:
    """Global SHAP summary — mean absolute SHAP per feature."""
    mean_shap = pd.Series(
        np.abs(shap_values).mean(axis=0),
        index=X_clean.columns
    ).sort_values(ascending=True).tail(12)

    fig, ax = plt.subplots(figsize=(8, 5))
    mean_shap.plot(kind="barh", ax=ax, color=COLORS["secondary"], edgecolor="white")
    ax.set_title("Mean |SHAP value| — global feature impact on price deviation", fontsize=11)
    ax.set_xlabel("Mean |SHAP value|")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "shap_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Plot saved: {path}")


def _plot_shap_by_signal(shap_df: pd.DataFrame) -> None:
    """Average top-driver SHAP values broken down by pricing signal."""
    feature_cols = [c for c in shap_df.columns if c not in [
        "top_3_drivers", "product_id", "title", "category",
        "price", "price_vs_cat_avg", "pricing_signal"
    ]]

    if not feature_cols:
        return

    signal_shap = shap_df.groupby("pricing_signal")[feature_cols].mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    signal_shap.T.plot(kind="bar", ax=ax, edgecolor="white", alpha=0.85)
    ax.set_title("Average SHAP values by pricing signal", fontsize=12)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Mean SHAP value")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="Pricing signal", bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.axhline(0, color="black", linewidth=0.8)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "shap_by_signal.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Plot saved: {path}")


def main():
    print("=" * 60)
    print("  Modeling + SHAP Explainability")
    print("=" * 60)

    df = load_data()
    drift_df = detect_drift(df)
    df, feature_cols = engineer_features(df)
    model, X, y = train_model(df, feature_cols)
    if model is None:
        print("\n[!] Model training failed. Check data quality.")
        return

    shap_df = explain_with_shap(model, X, df)

    print("\n" + "=" * 60)
    print("  Modeling complete.")
    print(f"  All outputs saved to '{RESULTS_DIR}/'")
    print(f"  Plots saved to '{PLOTS_DIR}/'")
    print("=" * 60)


if __name__ == "__main__":
    main()