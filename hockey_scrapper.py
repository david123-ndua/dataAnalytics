import os
import time
import requests
import pandas as pd

from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ----------------------------------
# 1. SETTINGS
# ----------------------------------

URL = "https://www.scrapethissite.com/pages/forms/"
HEADERS = {"User-Agent": "Mozilla/5.0"}
PER_PAGE = 100
MAX_PAGES = 100         
PAGE_DELAY = 1.0         
CSV_FILE = "hockey_teams.csv"

COLUMNS = ["Team", "Year", "Wins", "Losses", "OT Losses",
           "Win Pct", "GF", "GA", "Goal Diff"]

folder = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(folder, CSV_FILE)


session = requests.Session()
retry = Retry(total=3, backoff_factor=2,
              status_forcelist=[429, 500, 502, 503, 504],
              allowed_methods=["GET"])
session.mount("https://", HTTPAdapter(max_retries=retry))
session.mount("http://", HTTPAdapter(max_retries=retry))


rows = []
seen = set()

for page in range(1, MAX_PAGES + 1):

    print(f"Reading page {page}... ({len(rows)} rows so far)")

    try:
        response = session.get(
            URL,
            params={"page_num": page, "per_page": PER_PAGE},
            headers=HEADERS,
            timeout=30,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        print("Request failed:", error)
        break

    soup = BeautifulSoup(response.text, "html.parser")
    team_rows = soup.select("tr.team")

    if not team_rows:
        print("No more rows - end of the table.")
        break

    added = 0
    for tr in team_rows:
        cells = [" ".join(td.get_text().split()) for td in tr.find_all("td")]
        if len(cells) < 9:
            continue

        key = (cells[0], cells[1])         
        if key in seen:
            continue
        seen.add(key)

        rows.append(dict(zip(COLUMNS, cells[:9])))
        added += 1

    if added == 0:
        print("Page added no new rows - stopping.")
        break

    time.sleep(PAGE_DELAY)



df = pd.DataFrame(rows, columns=COLUMNS)

for col in COLUMNS[1:]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df.to_csv(csv_path, index=False, encoding="utf-8-sig")

print("\n" + "=" * 45)
print("SCRAPING COMPLETED")
print("=" * 45)
print("Rows collected:", len(df))
print("Missing values per column:")
print(df.isna().sum())
print("CSV saved at:", csv_path)
print("\nFirst 10 rows:")
print(df.head(10).to_string(index=False))
