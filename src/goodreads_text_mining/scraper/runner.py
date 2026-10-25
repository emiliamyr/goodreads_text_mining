import random
import time
from selenium import webdriver

from goodreads_text_mining.config import (
    BOOK_DELAY_RANGE,
    CSV_FILE,
    LIST_DELAY_RANGE,
    LIST_URL,
    PROGRESS_FILE,
)
from goodreads_text_mining.scraper.driver import fetch_with_retry
from goodreads_text_mining.scraper.parser import parse_book_details, parse_list_page_urls
from goodreads_text_mining.scraper.storage import (
    append_book_to_csv,
    load_progress,
    save_progress,
)


def fetch_book_urls(driver: webdriver.Chrome, pages_to_scrape: int = 1) -> list[str]:
    print("--- PHASE 1: Collecting book links ---")
    progress = load_progress(PROGRESS_FILE)
    completed_pages = set(progress["completed_list_pages"])
    book_links = list(progress["book_urls"])

    for page in range(1, pages_to_scrape + 1):
        if page in completed_pages:
            print(f"Skipping cached list page {page}...")
            continue

        url = f"{LIST_URL}?page={page}"
        print(f"Fetching list - page {page}...")

        page_source = fetch_with_retry(driver, url, wait_time=3)
        if page_source is None:
            print(f"Error fetching page {page}. Progress saved; stop and retry later.")
            break

        extracted_urls = parse_list_page_urls(page_source)
        for full_url in extracted_urls:
            if full_url not in book_links:
                book_links.append(full_url)

        completed_pages.add(page)
        progress["completed_list_pages"] = sorted(completed_pages)
        progress["book_urls"] = book_links
        save_progress(PROGRESS_FILE, progress)
        time.sleep(random.uniform(*LIST_DELAY_RANGE))

    print(f"Total links collected: {len(book_links)}\n")
    return book_links


def scrape_book_details(
    driver: webdriver.Chrome, book_urls: list[str], limit: int = 100
) -> int:
    print(f"--- PHASE 2: Fetching details for up to {limit} books ---")
    saved_count = 0

    for idx, url in enumerate(book_urls[:limit], start=1):
        print(f"[{idx}/{limit}] Scraping: {url}")

        try:
            page_source = fetch_with_retry(driver, url, wait_time=5)
            if page_source is None:
                print("Stopping after unsuccessful fetch. Run later to resume.")
                break

            book_data = parse_book_details(page_source, url)
            append_book_to_csv(book_data, CSV_FILE)

            saved_count += 1
            print(f" Saved to CSV: {book_data['title']}")

        except Exception as e:
            print(f"An error occurred while processing {url}: {e}")

        time.sleep(random.uniform(*BOOK_DELAY_RANGE))

    return saved_count