from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import hashlib
import os
from datetime import datetime


CATEGORIES = {
    "electronics": "https://www.amazon.in/s?k=wireless+earphones",
    "mobile":      "https://www.amazon.in/s?k=smartphones+under+20000",
    "laptops":     "https://www.amazon.in/s?k=laptops+under+60000",
}

OUTPUT_CSV = "scraped_prices.csv"
MAX_PAGES  = 3
SLEEP_MIN  = 3.0
SLEEP_MAX  = 6.0
HEADLESS   = True    

def make_driver() -> webdriver.Chrome:
    opts = Options()
    if HEADLESS:
        opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_experimental_option("excludeSwitches", ["enable-automation"])
    opts.add_experimental_option("useAutomationExtension", False)
    opts.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
    opts.add_argument("--window-size=1400,900")
    opts.add_argument("--lang=en-IN")

    driver  = webdriver.Chrome(options=opts)

    driver.execute_cdp_cmd(
        "Page.addScriptToEvaluateOnNewDocument",
        {"source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"}
    )
    return driver

#Helpers 

def make_product_id(title: str) -> str:
    return hashlib.md5(str(title).encode()).hexdigest()[:12]

def parse_price(raw: str) -> float | None:
    try:
        return float(str(raw).replace("₹", "").replace(",", "").strip())
    except (ValueError, AttributeError):
        return None

def parse_rating(raw: str) -> float | None:
    try:
        return float(str(raw).strip().split()[0])
    except (ValueError, AttributeError, IndexError):
        return None

def parse_review_count(raw: str) -> int | None:
    try:
        cleaned = str(raw).replace(",", "").replace("(", "").replace(")", "").strip()
        return int(cleaned.split()[0])
    except (ValueError, AttributeError, IndexError):
        return None

#Parsing

def scrape_amazon_page(soup: BeautifulSoup, category: str) -> list[dict]:
    """
    Parse one Amazon search results page.
    Amazon's search result cards use data-component-type='s-search-result'.
    Each card contains title, price, rating, review count, and stock status."""
    timestamp = datetime.utcnow().isoformat()
    records   = []

    cards = soup.select("div[data-component-type='s-search-result']")
    if not cards:
        return records

    for card in cards:
        # Title
        title_el = card.select_one("h2 a span") or card.select_one("h2 span")
        title    = title_el.get_text(strip=True) if title_el else None
        if not title or len(title) < 5:
            continue

        #Current price
        whole_el    = card.select_one(".a-price-whole")
        fraction_el = card.select_one(".a-price-fraction")
        if whole_el:
            whole    = str(whole_el.get_text()).replace(",", "").replace(".", "").strip()
            fraction = fraction_el.get_text().strip() if fraction_el else "00"
            price    = parse_price(f"{whole}.{fraction}")
        else:
            price = None

        #Original price
        original_el    = card.select_one(".a-price.a-text-price span.a-offscreen")
        original_price = parse_price(original_el.get_text()) if original_el else price

        #Discount
        discount_pct = None
        if price and original_price and original_price > price:
            discount_pct = round((original_price - price) / original_price * 100, 1)

        #Rating
        rating_el = card.select_one("span[aria-label*='out of']")
        rating    = None
        if rating_el:
            rating = parse_rating(rating_el.get("aria-label", ""))

        #Review count
        review_el    = card.select_one("span[aria-label*='ratings']") or \
                       card.select_one("a span.a-size-base")
        review_count = None
        if review_el:
            review_count = parse_review_count(review_el.get_text())

        # Stock status
        badge_el     = card.select_one(".a-badge-text")
        badge_text   = badge_el.get_text(strip=True).lower() if badge_el else ""
        stock_status = "out_of_stock" if "unavailable" in badge_text else "in_stock"

        #Skip cards with no price (usually sponsored ads)
        if price is None:
            continue

        records.append({
            "product_id":     make_product_id(title),
            "title":          title,
            "price":          price,
            "original_price": original_price,
            "discount_pct":   discount_pct,
            "rating":         rating,
            "review_count":   review_count,
            "stock_status":   stock_status,
            "category":       category,
            "source":         "scrape_amazon",
            "timestamp":      timestamp,
        })

    return records

#Core loop

def scrape_category(driver: webdriver.Chrome, category: str, base_url: str) -> list[dict]:
    records = []

    for page in range(1, MAX_PAGES + 1):
        url = f"{base_url}&page={page}"
        print(f"  [{category}] page {page}")
        driver.get(url)

        try:
            WebDriverWait(driver, 12).until(
                EC.presence_of_element_located(
                    (By.CSS_SELECTOR, "div[data-component-type='s-search-result']")
                )
            )
        except Exception:
            print(f"  [!] Timed out waiting for product cards on page {page}.")
            print(f"      Amazon may be showing a CAPTCHA. Set HEADLESS=False to check.")
            break

        driver.execute_script(f"window.scrollTo(0, {random.randint(400, 800)})")
        time.sleep(random.uniform(1.0, 2.0))
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight)")
        time.sleep(random.uniform(1.0, 1.5))

        soup         = BeautifulSoup(driver.page_source, "html.parser")
        page_records = scrape_amazon_page(soup, category)

        if not page_records:
            print(f"  [!] 0 products parsed. Amazon layout may have changed.")
            print(f"      Set HEADLESS=False to debug visually.")
            break

        records.extend(page_records)
        print(f"  -> {len(page_records)} products")
        time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))

    print(f"  Total for '{category}': {len(records)} records")
    return records

def validate(df: pd.DataFrame) -> None:
    print("\n── Data quality ──────────────────────────────────────")
    print(f"  Total rows:             {len(df)}")
    print(f"  With price:             {df['price'].notna().sum()}")
    print(f"  With rating:            {df['rating'].notna().sum()}")
    print(f"  With review_count:      {df['review_count'].notna().sum()}")
    print(f"  With discount_pct:      {df['discount_pct'].notna().sum()}")
    print(f"  Categories: {df['category'].value_counts().to_dict()}")
    if df["price"].notna().any():
        print(f"  Price range: Rs.{df['price'].min():,.0f} - Rs.{df['price'].max():,.0f}")
    print("──────────────────────────────────────────────────────")


def main():
    print("[*] Starting browser...")
    driver      = make_driver()
    all_records = []

    try:
        for category, url in CATEGORIES.items():
            print(f"\n[*] Category: {category}")
            records = scrape_category(driver, category, url)
            all_records.extend(records)
    finally:
        driver.quit()
        print("\n[*] Browser closed")

    if not all_records:
        print("[!] No records collected.")
        print("    Set HEADLESS=False and re-run to see what's happening in the browser.")
        print("    Common cause: Amazon CAPTCHA — solve it once manually and re-run.")
        return

    df = pd.DataFrame(all_records)

    if os.path.exists(OUTPUT_CSV):
        existing = pd.read_csv(OUTPUT_CSV)
        df       = pd.concat([existing, df], ignore_index=True)

    df.to_csv(OUTPUT_CSV, index=False)
    validate(df)
    print(f"\n[+] Saved {len(df)} total rows to '{OUTPUT_CSV}'")

if __name__ == "__main__":
    main()