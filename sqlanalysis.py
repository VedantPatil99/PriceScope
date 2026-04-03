import sqlite3
import pandas as pd
import os

DB_PATH    = "pricing.db"
TABLE      = "products"
OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def run(conn: sqlite3.Connection, label: str, sql: str, output_file: str) -> pd.DataFrame:
    print(f"\n{'─'*60}")
    print(f"[Q] {label}")
    print(f"{'─'*60}")
    try:
        df = pd.read_sql_query(sql, conn)
        path = os.path.join(OUTPUT_DIR, output_file)
        df.to_csv(path, index=False)
        print(df.head(15).to_string(index=False))
        print(f"\n    -> Saved to {path}  ({len(df)} rows)")
        return df
    except Exception as e:
        print(f"    [!] Query failed: {e}")
        return pd.DataFrame()


#Queries

Q1_VOLATILITY = """
SELECT
    product_id,
    title,
    category,
    COUNT(*)                                    AS observation_count,
    ROUND(AVG(price), 2)                        AS avg_price,
    ROUND(MIN(price), 2)                        AS min_price,
    ROUND(MAX(price), 2)                        AS max_price,
    ROUND(MAX(price) - MIN(price), 2)           AS price_range,
    -- SQLite has no STDDEV; approximate with variance formula
    ROUND(
        SQRT(
            AVG(price * price) - AVG(price) * AVG(price)
        ), 2
    )                                           AS price_stddev
FROM {table}
WHERE price IS NOT NULL
GROUP BY product_id, title, category
HAVING COUNT(*) > 1
ORDER BY price_stddev DESC
LIMIT 50;
""".format(table=TABLE)


Q2_CATEGORY_FREQ = """
SELECT
    category,
    COUNT(DISTINCT product_id)                          AS unique_products,
    COUNT(*)                                            AS total_observations,
    ROUND(AVG(price), 2)                                AS avg_price,
    ROUND(MAX(price) - MIN(price), 2)                   AS max_price_swing,
    ROUND(
        (MAX(price) - MIN(price)) / NULLIF(MIN(price), 0) * 100,
        1
    )                                                   AS price_swing_pct
FROM {table}
WHERE price IS NOT NULL
GROUP BY category
ORDER BY price_swing_pct DESC;
""".format(table=TABLE)


Q3_PRICE_REVIEW_CORR = """
SELECT
    category,
    ROUND(AVG(price), 2)                        AS avg_price,
    ROUND(AVG(review_count), 0)                 AS avg_reviews,
    ROUND(AVG(rating), 2)                       AS avg_rating,
    -- Price-to-review ratio: low = high reviews relative to price (value signal)
    ROUND(AVG(price) / NULLIF(AVG(review_count), 0), 4) AS price_per_review,
    COUNT(DISTINCT product_id)                  AS products
FROM {table}
WHERE price IS NOT NULL
  AND review_count IS NOT NULL
  AND review_count > 0
GROUP BY category
ORDER BY price_per_review ASC;
""".format(table=TABLE)


Q4_ROLLING_AVG = """
SELECT
    product_id,
    title,
    category,
    timestamp,
    price,
    ROUND(
        AVG(price) OVER (
            PARTITION BY product_id
            ORDER BY timestamp
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ), 2
    )                                           AS rolling_avg_7d,
    ROUND(
        price - AVG(price) OVER (
            PARTITION BY product_id
            ORDER BY timestamp
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ), 2
    )                                           AS deviation_from_avg
FROM {table}
WHERE price IS NOT NULL
ORDER BY product_id, timestamp;
""".format(table=TABLE)


Q5_FLOOR_CEILING = """
SELECT
    category,
    ROUND(MIN(price), 2)                        AS price_floor,
    ROUND(MAX(price), 2)                        AS price_ceiling,
    ROUND(AVG(price), 2)                        AS avg_price,
    ROUND(
        (AVG(price) - MIN(price)) /
        NULLIF(MAX(price) - MIN(price), 0) * 100,
        1
    )                                           AS avg_position_in_range_pct,
    COUNT(DISTINCT product_id)                  AS products
FROM {table}
WHERE price IS NOT NULL
GROUP BY category
ORDER BY price_ceiling DESC;
""".format(table=TABLE)


Q6_CATEGORY_RANKING = """
SELECT
    category,
    ROUND(AVG(price), 2)                        AS avg_price,
    ROUND(AVG(rating), 2)                       AS avg_rating,
    ROUND(AVG(review_count), 0)                 AS avg_reviews,
    -- Value score: rating × log(reviews) / price (higher = better value)
    ROUND(
        AVG(rating) * LOG(NULLIF(AVG(review_count), 0) + 1)
        / NULLIF(AVG(price), 0) * 1000,
        3
    )                                           AS value_score,
    RANK() OVER (ORDER BY AVG(rating) DESC)     AS rank_by_rating,
    RANK() OVER (ORDER BY AVG(review_count) DESC) AS rank_by_popularity
FROM {table}
WHERE price IS NOT NULL
  AND rating IS NOT NULL
  AND review_count IS NOT NULL
GROUP BY category
HAVING COUNT(DISTINCT product_id) >= 3
ORDER BY value_score DESC;
""".format(table=TABLE)


Q7_GAP_QUERY = """
WITH category_stats AS (
    SELECT
        category,
        AVG(price)        AS cat_avg_price,
        AVG(review_count) AS cat_avg_reviews
    FROM {table}
    WHERE price IS NOT NULL AND review_count IS NOT NULL
    GROUP BY category
)
SELECT
    p.product_id,
    p.title,
    p.category,
    ROUND(p.price, 2)                           AS price,
    ROUND(p.review_count, 0)                    AS review_count,
    ROUND(p.rating, 2)                          AS rating,
    ROUND(cs.cat_avg_price, 2)                  AS category_avg_price,
    ROUND(cs.cat_avg_reviews, 0)                AS category_avg_reviews,
    ROUND(p.price / NULLIF(cs.cat_avg_price, 0) * 100, 1)
                                                AS price_vs_cat_avg_pct,
    ROUND(p.review_count / NULLIF(cs.cat_avg_reviews, 0) * 100, 1)
                                                AS reviews_vs_cat_avg_pct,
    CASE
        WHEN p.price < cs.cat_avg_price
         AND p.review_count > cs.cat_avg_reviews
        THEN 'HIGH_DEMAND_LOW_PRICE'     -- likely promotional pricing
        WHEN p.price > cs.cat_avg_price
         AND p.review_count > cs.cat_avg_reviews
        THEN 'HIGH_DEMAND_PREMIUM'       -- strong brand, holds price
        WHEN p.price < cs.cat_avg_price
         AND p.review_count < cs.cat_avg_reviews
        THEN 'LOW_DEMAND_DISCOUNT'       -- possible clearance
        ELSE 'STANDARD'
    END                                         AS pricing_signal
FROM {table} p
JOIN category_stats cs ON p.category = cs.category
WHERE p.price IS NOT NULL
  AND p.review_count IS NOT NULL
ORDER BY pricing_signal, p.category, price_vs_cat_avg_pct ASC;
""".format(table=TABLE)

def main():
    if not os.path.exists(DB_PATH):
        print(f"[!] Database '{DB_PATH}' not found.")
        print("    Run section1_kaggle_loader.py first.")
        return

    conn = sqlite3.connect(DB_PATH)

    row_count = pd.read_sql_query(f"SELECT COUNT(*) AS n FROM {TABLE}", conn).iloc[0]["n"]
    print(f"[+] Connected to '{DB_PATH}' — {row_count} rows in '{TABLE}'")

    if row_count == 0:
        print("[!] Table is empty. Load data first.")
        conn.close()
        return

    run(conn, "Price volatility per product",        Q1_VOLATILITY,    "q1_price_volatility.csv")
    run(conn, "Price change frequency by category",  Q2_CATEGORY_FREQ, "q2_category_frequency.csv")
    run(conn, "Price vs review count (demand signal)",Q3_PRICE_REVIEW_CORR, "q3_price_review_correlation.csv")
    run(conn, "7-day rolling average price",          Q4_ROLLING_AVG,   "q4_rolling_avg.csv")
    run(conn, "Price floor and ceiling by category",  Q5_FLOOR_CEILING, "q5_floor_ceiling.csv")
    run(conn, "Category performance ranking",         Q6_CATEGORY_RANKING, "q6_category_ranking.csv")
    run(conn, "Review spike → price signal", Q7_GAP_QUERY, "q7_gap_query.csv")

    conn.close()

    print(f"\n{'='*60}")
    print(f"[+] All queries complete. Results saved to '{OUTPUT_DIR}/'")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()