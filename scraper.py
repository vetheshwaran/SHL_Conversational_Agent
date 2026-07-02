"""
SHL Product Catalog Scraper
----------------------------
Scrapes https://www.shl.com/solutions/products/product-catalog/
restricted to "Individual Test Solutions" (excludes "Pre-packaged Job Solutions").

NOTE: Run this on your own machine — shl.com is not reachable from the
sandbox this code was authored in, so this script is untested against the
live site. The catalog page is paginated and table-based as of past scrapes
of this URL; inspect the actual page (`view-source:` or browser devtools)
and adjust the SELECTORS below if SHL has changed their markup.

Usage:
    pip install requests beautifulsoup4 lxml tqdm
    python scraper.py --out data/catalog.json

Output schema (one entry per assessment):
{
    "id": "java-8-new",                 # slug, used as stable key
    "name": "Java 8 (New)",
    "url": "https://www.shl.com/solutions/products/product-catalog/view/java-8-new/",
    "test_type": ["K"],                 # SHL letter codes, e.g. K, P, A, B, C, D, E, S
    "remote_testing": true,
    "adaptive_irt": false,
    "duration_minutes": 15,
    "description": "Short description scraped from the detail page, if available.",
    "job_levels": ["Mid-Professional"], # if exposed by the catalog
}
"""

import argparse
import json
import re
import time
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

BASE = "https://www.shl.com"
CATALOG_URL = "https://www.shl.com/solutions/products/product-catalog/"

# The real catalog page is a JS-driven table with two tabs:
# "Pre-packaged Job Solutions" and "Individual Test Solutions".
# It paginates via query params like `?start=0&type=1` (type=1 is usually
# Individual Test Solutions, type=2 Job Solutions) — verify this in devtools
# Network tab before trusting it. Adjust PARAMS/SELECTORS accordingly.

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SHLCatalogScraper/1.0; +research use)"
}

TEST_TYPE_MAP = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


def fetch(url: str, params: dict | None = None) -> BeautifulSoup:
    resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "lxml")


def discover_listing_pages(individual_only: bool = True):
    """
    Yields (page_url, params) tuples covering every page of the
    Individual Test Solutions tab. SHL's catalog paginates 12 items/page
    historically via `start` query param.
    """
    start = 0
    page_size = 12
    type_param = 1 if individual_only else 2  # VERIFY against live site
    while True:
        yield CATALOG_URL, {"start": start, "type": type_param}
        start += page_size


def parse_listing_page(soup: BeautifulSoup):
    """
    Returns list of dicts with at least {name, url, test_type} scraped from
    one listing page's table rows. Returns [] when there are no more rows
    (used as the pagination stop condition).
    """
    rows = soup.select("table tr")  # ADJUST: inspect real table/row selector
    items = []
    for row in rows:
        link = row.select_one("a")
        if not link or not link.get("href"):
            continue
        name = link.get_text(strip=True)
        href = urljoin(BASE, link["href"])

        # Test type badges are usually short letter codes in a dedicated column
        type_cell = row.select_one(".test-type, td:last-child")
        codes = []
        if type_cell:
            codes = re.findall(r"\b([ABCDEKPS])\b", type_cell.get_text(" ", strip=True))

        remote = bool(row.select_one(".catalogue__circle.-yes, [title*=Remote]"))
        adaptive = bool(row.select_one(".catalogue__circle.-yes ~ .catalogue__circle.-yes"))

        items.append(
            {
                "name": name,
                "url": href,
                "test_type": sorted(set(codes)),
                "remote_testing": remote,
                "adaptive_irt": adaptive,
            }
        )
    return items


def enrich_with_detail_page(item: dict) -> dict:
    """Fetch each assessment's own page for description / duration / job level."""
    try:
        soup = fetch(item["url"])
    except Exception as e:
        item["description"] = ""
        item["duration_minutes"] = None
        item["job_levels"] = []
        item["_scrape_error"] = str(e)
        return item

    desc_el = soup.select_one(".product-catalogue-description, .description, main p")
    item["description"] = desc_el.get_text(" ", strip=True) if desc_el else ""

    duration_match = re.search(r"(\d+)\s*(?:minutes|mins|min)\b", soup.get_text(" "))
    item["duration_minutes"] = int(duration_match.group(1)) if duration_match else None

    job_level_el = soup.select_one(".job-level, [data-field=job-level]")
    item["job_levels"] = (
        [s.strip() for s in job_level_el.get_text(",", strip=True).split(",")]
        if job_level_el
        else []
    )
    return item


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def scrape_all(individual_only=True, enrich=True, delay=0.5):
    all_items = []
    seen_urls = set()
    for page_url, params in discover_listing_pages(individual_only):
        soup = fetch(page_url, params=params)
        items = parse_listing_page(soup)
        if not items:
            break  # no more pages
        new = [i for i in items if i["url"] not in seen_urls]
        if not new:
            break
        for i in new:
            seen_urls.add(i["url"])
        all_items.extend(new)
        time.sleep(delay)

    if enrich:
        for item in tqdm(all_items, desc="Enriching detail pages"):
            enrich_with_detail_page(item)
            time.sleep(delay)

    for item in all_items:
        item["id"] = slugify(item["name"])

    return all_items


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/catalog.json")
    parser.add_argument("--no-enrich", action="store_true")
    args = parser.parse_args()

    catalog = scrape_all(individual_only=True, enrich=not args.no_enrich)
    with open(args.out, "w") as f:
        json.dump(catalog, f, indent=2)
    print(f"Scraped {len(catalog)} Individual Test Solutions -> {args.out}")
