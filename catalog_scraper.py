import re
import time
import os
import requests
import pandas as pd

from bs4 import BeautifulSoup
from urllib.parse import urljoin
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_URL = "https://practice.scrapingcentral.com"
PRODUCTS_URL = BASE_URL + "/products"

HEADERS = {"User-Agent": "Mozilla/5.0"}

CSV_FILE = "catalog_products.csv"

TARGET_ROWS = 1000      # stop once this many products are collected
MAX_PAGES = 300         # safety limit so the loop can never run forever
SAVE_EVERY = 50         # write the CSV after every 50 new products
PAGE_DELAY = 1.0        # seconds between catalogue pages
PRODUCT_DELAY = 0.25    # seconds between product pages

COLUMNS = [
    "Product ID",
    "Product Name",
    "Date Posted",
    "Price",
    "Rating",
    "Availability",
    "Catalogue Page",
    "Product URL",
]

folder = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(folder, CSV_FILE)



session = requests.Session()

retry_strategy = Retry(
    total=3,
    connect=3,
    read=3,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
)

adapter = HTTPAdapter(max_retries=retry_strategy)
session.mount("https://", adapter)
session.mount("http://", adapter)

products = []
seen_urls = set()

if os.path.exists(csv_path):
    old = pd.read_csv(csv_path)
    old.columns = old.columns.str.strip()
    old = old.rename(columns={"Rating (out of 5)": "Rating"})
    old = old.reindex(columns=COLUMNS)
    products = old.to_dict("records")
    seen_urls = set(old["Product URL"].dropna())
    print(f"Resuming: {len(products)} products already saved.")


def save_csv():
    pd.DataFrame(products, columns=COLUMNS).to_csv(
        csv_path, index=False, encoding="utf-8-sig"
    )


def clean_text(text):
    return " ".join(text.split()) if text else ""


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def get_product_details(product_url):
    """Return (name, rating) or (None, None) if the page could not be read."""
    try:
        response = session.get(product_url, headers=HEADERS, timeout=30)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        heading = soup.find("h1")
        name = clean_text(heading.get_text(" ", strip=True)) if heading else None

        page_text = clean_text(soup.get_text(" ", strip=True))
        rating_match = re.search(
            r"Rating\s+(\d+(?:\.\d+)?)\s*/\s*5", page_text, re.I
        )
        rating = to_float(rating_match.group(1)) if rating_match else None

        return name, rating

    except requests.RequestException as error:
        print("  Product page failed:", product_url)
        print("  Reason:", error)
        return None, None


page = 1
new_since_save = 0

while len(products) < TARGET_ROWS and page <= MAX_PAGES:

    page_url = PRODUCTS_URL if page == 1 else f"{PRODUCTS_URL}?page={page}"
    print(f"\nReading catalogue page {page}... ({len(products)}/{TARGET_ROWS} collected)")

    try:
        response = session.get(page_url, headers=HEADERS, timeout=30)
        response.raise_for_status()
    except requests.RequestException as error:
        print(f"Could not read catalogue page {page}: {error}")
        print("Stopping. Run the script again to resume from the saved CSV.")
        break

    soup = BeautifulSoup(response.text, "html.parser")

    listing = {}
    for link in soup.select('a[href^="/products/"]'):
        href = link.get("href", "")
        text = clean_text(link.get_text(" ", strip=True))
        if len(text) >= len(listing.get(href, "")):
            listing[href] = text

    if not listing:
        print("No products on this page - end of the catalogue reached.")
        break

    print("Product links found:", len(listing))

    for href, listing_text in listing.items():

        if len(products) >= TARGET_ROWS:
            break

        product_url = urljoin(BASE_URL, href)

        if product_url in seen_urls:
            continue

        sku_match = re.search(r"\bC108-\d{5}\b", listing_text)
        sku = sku_match.group(0) if sku_match else None

        price_match = re.search(r"\$\s*(\d+(?:\.\d{2})?)", listing_text)
        price = to_float(price_match.group(1)) if price_match else None

        name, rating = get_product_details(product_url)

        if name is None:
            continue

        if re.search(r"\bout of stock\b", listing_text, re.I):
            availability = "Out of stock"
        elif re.search(r"\bin stock\b", listing_text, re.I):
            availability = "In stock"
        else:
            availability = None

        seen_urls.add(product_url)
        products.append({
            "Product ID": sku,
            "Product Name": name,
            "Date Posted": "Not displayed",
            "Price": price,
            "Rating": rating,
            "Availability": availability,
            "Catalogue Page": page,
            "Product URL": product_url,
        })

        new_since_save += 1
        if new_since_save >= SAVE_EVERY:
            save_csv()
            new_since_save = 0
            print(f"  Checkpoint saved ({len(products)} products).")

        time.sleep(PRODUCT_DELAY)

    page += 1
    time.sleep(PAGE_DELAY)


# ----------------------------------
# 6. FINAL SAVE AND SUMMARY
# ----------------------------------

products = products[:TARGET_ROWS]
save_csv()

df = pd.DataFrame(products, columns=COLUMNS)

print("\n" + "=" * 45)
print("SCRAPING COMPLETED")
print("=" * 45)
print("Products collected:", len(df))
print("Missing prices:", df["Price"].isna().sum())
print("Missing ratings:", df["Rating"].isna().sum())
print("CSV saved at:", csv_path)

if len(df) < TARGET_ROWS:
    print(f"\nOnly {len(df)} products found; the site may have fewer than {TARGET_ROWS}.")

print("\nFirst 10 products:")
print(df.head(10).to_string(index=False))
