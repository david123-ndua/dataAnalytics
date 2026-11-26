
import re
import time
import os
import requests
import pandas as pd

from bs4 import BeautifulSoup
from urllib.parse import urljoin
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ----------------------------------
# 1. WEBSITE SETTINGS
# ----------------------------------

BASE_URL = "https://practice.scrapingcentral.com"
PRODUCTS_URL = BASE_URL + "/products"

HEADERS = {
    "User-Agent": "Mozilla/5.0"
}

CSV_FILE = "catalog_products.csv"


# ----------------------------------
# 2. CREATE A SESSION WITH RETRIES
# ----------------------------------

session = requests.Session()

retry_strategy = Retry(
    total=3,
    connect=3,
    read=3,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"]
)

adapter = HTTPAdapter(max_retries=retry_strategy)

session.mount("https://", adapter)
session.mount("http://", adapter)


# ----------------------------------
# 3. STORAGE
# ----------------------------------

products = []
seen_urls = set()


# ----------------------------------
# 4. CLEAN TEXT
# ----------------------------------

def clean_text(text):
    return " ".join(text.split()) if text else ""


# ----------------------------------
# 5. GET PRODUCT DETAILS
# ----------------------------------

def get_product_details(product_url):

    try:
        response = session.get(
            product_url,
            headers=HEADERS,
            timeout=30
        )

        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        heading = soup.find("h1")

        name = (
            clean_text(heading.get_text(" ", strip=True))
            if heading else "Not available"
        )

        page_text = clean_text(soup.get_text(" ", strip=True))

        rating_match = re.search(
            r"Rating\s+(\d+(?:\.\d+)?)\s*/\s*5",
            page_text,
            re.I
        )

        rating = (
            rating_match.group(1)
            if rating_match else "Not available"
        )

        return name, rating

    except requests.RequestException as error:

        print("Product page failed:", product_url)
        print("Reason:", error)

        return "Not available", "Not available"


# ----------------------------------
# 6. SCRAPE CATALOGUE PAGES
# ----------------------------------

for page in range(1, 6):

    if page == 1:
        page_url = PRODUCTS_URL
    else:
        page_url = f"{PRODUCTS_URL}?page={page}"

    print(f"\nReading catalogue page {page}...")

    try:
        response = session.get(
            page_url,
            headers=HEADERS,
            timeout=30
        )

        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        product_links = soup.select('a[href^="/products/"]')

        print("Product links found:", len(product_links))

        for link in product_links:

            product_url = urljoin(
                BASE_URL,
                link.get("href", "")
            )

            # Prevent duplicate products
            if product_url in seen_urls:
                continue

            seen_urls.add(product_url)

            listing_text = clean_text(
                link.get_text(" ", strip=True)
            )

            # Extract product ID
            sku_match = re.search(
                r"\bC108-\d{5}\b",
                listing_text
            )

            sku = (
                sku_match.group(0)
                if sku_match else "Not available"
            )

            # Extract price
            price_match = re.search(
                r"\$\s*(\d+(?:\.\d{2})?)",
                listing_text
            )

            price = (
                price_match.group(1)
                if price_match else "Not available"
            )

            # Extract product name and rating
            name, rating = get_product_details(product_url)

            # Check availability
            if re.search(r"\bout of stock\b", listing_text, re.I):
                availability = "Out of stock"

            elif re.search(r"\bin stock\b", listing_text, re.I):
                availability = "In stock"

            else:
                availability = "Not available"

            # Save product information
            products.append({

                "Product ID": sku,
                "Product Name": name,
                "Date Posted": "Not displayed",
                "Price": price,
                "Rating (out of 5)": rating,
                "Availability": availability,
                "Catalogue Page": page,
                "Product URL": product_url

            })

            time.sleep(0.25)

        print(f"Page {page} completed successfully.")

    except requests.RequestException as error:

        print(f"Could not read catalogue page {page}.")
        print("Reason:", error)

    time.sleep(1)


# ----------------------------------
# 7. CREATE DATAFRAME
# ----------------------------------

columns = [
    "Product ID",
    "Product Name",
    "Date Posted",
    "Price",
    "Rating (out of 5)",
    "Availability",
    "Catalogue Page",
    "Product URL"
]

df = pd.DataFrame(products, columns=columns)


# ----------------------------------
# 8. SAVE DATA TO CSV
# ----------------------------------

# Save CSV in the same folder as this Python file
folder = os.path.dirname(os.path.abspath(__file__))

csv_path = os.path.join(folder, CSV_FILE)

df = pd.DataFrame(products, columns=columns)

df.to_csv(
    csv_path,
    index=False,
    header=True,
    encoding="utf-8-sig"
)

print("CSV saved with headers successfully!")


# ----------------------------------
# 9. DISPLAY RESULTS
# ----------------------------------

print("\n" + "=" * 45)
print("SCRAPING COMPLETED")
print("=" * 45)

print("Products collected:", len(df))

print("CSV file saved at:")
print(csv_path)

print("\nFirst 10 products:")

print(df.head(10).to_string(index=False))

print("\n" + "=" * 45)
