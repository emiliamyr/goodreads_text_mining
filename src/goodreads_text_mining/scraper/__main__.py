from goodreads_text_mining.config import CSV_FILE
from goodreads_text_mining.scraper.driver import setup_driver
from goodreads_text_mining.scraper.runner import fetch_book_urls, scrape_book_details
from goodreads_text_mining.scraper.storage import load_existing_urls


def main() -> None:
    driver = setup_driver()

    try:
        urls = fetch_book_urls(driver, pages_to_scrape=20)

        if urls:
            existing_urls = load_existing_urls(CSV_FILE)
            new_urls = [u for u in urls if u not in existing_urls]

            print(
                f"Found {len(urls)} links. Skipped {len(urls) - len(new_urls)}"
                f" existing ones. To download: {len(new_urls)}\n"
            )

            if new_urls:
                saved_count = scrape_book_details(
                    driver, new_urls, limit=10000
                )
                print(
                    f"\n--- FINISHED --- Successfully scraped {saved_count} new books."
                )
            else:
                print("All collected books already exist in the CSV file.")

    finally:
        driver.quit()


if __name__ == "__main__":
    main()