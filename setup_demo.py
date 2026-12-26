"""Download a small demo catalog and one openly licensed video.

Nothing downloaded here is committed. Product photos come from
https://huggingface.co/datasets/ashraq/fashion-product-images-small, which states no
licence, so treat them as local test data only.
Clip: store-aisle-detection.mp4 from https://github.com/intel-iot-devkit/sample-videos,
CC BY 4.0, Intel Corporation.
"""

import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).parent
CATALOG_DIR = ROOT / "data" / "catalog"
VIDEO_PATH = ROOT / "data" / "videos" / "demo.mp4"
ROWS_URL = "https://datasets-server.huggingface.co/rows"
VIDEO_URL = ("https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/"
             "57978890822836f2b4743852f04f62fc511757e4/store-aisle-detection.mp4")
# Dataset subCategory -> the item types this project detects
CATEGORIES = {"Topwear": "top", "Bottomwear": "bottom", "Dress": "dress", "Shoes": "shoes",
              "Sandal": "shoes", "Flip Flops": "shoes", "Bags": "bag", "Headwear": "hat"}
JACKETS = {"Jackets", "Blazers", "Sweaters", "Sweatshirts", "Rain Jacket", "Nehru Jackets"}
HEADERS = {"User-Agent": "outfit-matching-demo/1.0"}


def get(url, **kwargs):
    """GET with a few retries, since both hosts rate-limit."""
    for attempt in range(5):
        response = requests.get(url, headers=HEADERS, timeout=60, **kwargs)
        if response.status_code not in (429, 500, 502, 503):
            break
        retry_after = response.headers.get("Retry-After", "")
        time.sleep(min(int(retry_after), 60) if retry_after.isdigit() else 2 ** attempt)
    response.raise_for_status()
    return response


def fetch_page(offset):
    """Save one page of product photos and return their catalog rows."""
    rows = get(ROWS_URL, params={
        "dataset": "ashraq/fashion-product-images-small",
        "config": "default", "split": "train", "offset": offset, "length": 100,
    }).json()["rows"]
    products = []
    for row in (r["row"] for r in rows):
        if row["subCategory"] not in CATEGORIES:
            continue
        image = Path("images") / f"{row['id']}.jpg"
        if not (CATALOG_DIR / image).exists():
            (CATALOG_DIR / image).write_bytes(get(row["image"]["src"]).content)
        category = "jacket" if row["articleType"] in JACKETS else CATEGORIES[row["subCategory"]]
        products.append([row["id"], row["productDisplayName"], image.as_posix(), category, row["baseColour"]])
    return products


def main(pages=20):
    catalog = CATALOG_DIR / "catalog.csv"
    if catalog.exists():
        print(f"Keeping existing {catalog}")
    else:
        (CATALOG_DIR / "images").mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(8) as pool:
            products = [p for page in pool.map(fetch_page, range(0, pages * 2000, 2000)) for p in page]
        with open(catalog, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["product_id", "product_name", "image_url", "category", "colour"])
            writer.writerows(products)
        print(f"Saved {len(products)} products to {catalog}")

    if VIDEO_PATH.exists():
        print(f"Keeping existing {VIDEO_PATH}")
    else:
        VIDEO_PATH.write_bytes(get(VIDEO_URL).content)
        VIDEO_PATH.with_suffix(".txt").write_text(
            "Casual street style: jackets, denim and sneakers #streetwear #ootd", encoding="utf-8")
        print(f"Saved {VIDEO_PATH}")


if __name__ == "__main__":
    main()
