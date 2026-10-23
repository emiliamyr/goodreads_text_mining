import os
import random
import time
import json
import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.common.exceptions import WebDriverException
from webdriver_manager.chrome import ChromeDriverManager

BASE_URL = 'https://www.goodreads.com'
CSV_FILE = 'data/raw/goodreads_test_results.csv'
PROGRESS_FILE = 'data/progress/goodreads_progress.json'
MAX_RETRIES = 4
LIST_DELAY_RANGE = (0.0, 3.0)
BOOK_DELAY_RANGE = (2.0, 5.0)


def setup_driver():
    """Initializes a headless Chrome browser mimicking a real user."""
    options = webdriver.ChromeOptions()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument(
        'user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36')

    return webdriver.Chrome(
        service=Service(ChromeDriverManager().install()), options=options
    )


def load_progress(file_path):
    if not os.path.exists(file_path):
        return {'completed_list_pages': [], 'book_urls': []}
    try:
        with open(file_path, encoding='utf-8') as progress_file:
            progress = json.load(progress_file)
    except (OSError, json.JSONDecodeError) as e:
        print(f'Failed to read progress file {file_path}: {e}')
        return {'completed_list_pages': [], 'book_urls': []}

    completed_pages = progress.get('completed_list_pages', [])
    book_urls = progress.get('book_urls', [])
    if not isinstance(completed_pages, list) or not isinstance(book_urls, list):
        return {'completed_list_pages': [], 'book_urls': []}
    return {'completed_list_pages': completed_pages, 'book_urls': book_urls}


def save_progress(file_path, progress):
    temporary_file = f'{file_path}.tmp'
    try:
        with open(temporary_file, 'w', encoding='utf-8') as progress_file:
            json.dump(progress, progress_file, indent=2)
        os.replace(temporary_file, file_path)
    except OSError as e:
        print(f'Failed to save progress file {file_path}: {e}')


def fetch_with_retry(driver, url, wait_time=5, max_retries=MAX_RETRIES):
    """Fetch a page using Selenium while backing off for temporary responses."""
    for attempt in range(max_retries):
        try:
            driver.get(url)
            time.sleep(wait_time)
            return driver.page_source
        except WebDriverException as e:
            if attempt == max_retries - 1:
                print(f'Failed to fetch page after {max_retries} attempts: {e}')
                return None

            backoff_time = min(60, 10 * (2 ** attempt))
            print(f'Request failed. Waiting {backoff_time}s before retry...')
            time.sleep(backoff_time)

    return None


def fetch_book_urls(driver, pages_to_scrape=1):
    print('--- PHASE 1: Collecting book links ---')
    progress = load_progress(PROGRESS_FILE)
    completed_pages = set(progress['completed_list_pages'])
    book_links = list(progress['book_urls'])
    list_url = 'https://www.goodreads.com/list/show/1.Best_Books_Ever'

    for page in range(1, pages_to_scrape + 1):
        if page in completed_pages:
            print(f'Skipping cached list page {page}...')
            continue

        url = f'{list_url}?page={page}'
        print(f'Fetching list - page {page}...')

        page_source = fetch_with_retry(driver, url, wait_time=3)
        if page_source is None:
            print(f'Error fetching page {page}. Progress saved; stop and retry later.')
            break

        soup = BeautifulSoup(page_source, 'html.parser')
        title_tags = soup.find_all('a', class_='bookTitle')

        for tag in title_tags:
            href = tag.get('href')
            if href:
                full_url = BASE_URL + href
                if full_url not in book_links:
                    book_links.append(full_url)

        completed_pages.add(page)
        progress['completed_list_pages'] = sorted(completed_pages)
        progress['book_urls'] = book_links
        save_progress(PROGRESS_FILE, progress)
        time.sleep(random.uniform(*LIST_DELAY_RANGE))

    print(f'Total links collected: {len(book_links)}\n')
    return book_links


def load_existing_urls(file_path):
    if os.path.exists(file_path):
        try:
            df_existing = pd.read_csv(file_path)
            if 'url' in df_existing.columns:
                return set(df_existing['url'].dropna())
        except Exception as e:
            print(f'Failed to read file {file_path}: {e}')
    return set()


def clean_soup(soup):
    """Removes non-essential tags to speed up parsing and reduce noise."""
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return soup


def scrape_book_details(driver, book_urls, csv_file, limit=100):
    print(f'--- PHASE 2: Fetching details for up to {limit} books ---')
    saved_count = 0

    for idx, url in enumerate(book_urls[:limit], start=1):
        print(f'[{idx}/{limit}] Scraping: {url}')

        try:
            page_source = fetch_with_retry(driver, url, wait_time=5)
            if page_source is None:
                print('Stopping after unsuccessful fetch. Run later to resume.')
                break

            soup = BeautifulSoup(page_source, 'html.parser')
            soup = clean_soup(soup)

            title_tag = soup.find('h1', {'data-testid': 'bookTitle'})
            title = title_tag.text.strip() if title_tag else 'No title'

            author_tag = soup.find('span', {'class': 'ContributorLink__name'})
            author = author_tag.text.strip() if author_tag else 'No author'

            description_tag = soup.find('div', {'data-testid': 'description'})
            description = (
                description_tag.text.strip() if description_tag else 'No description'
            )

            genres = []
            genre_tags = soup.find_all(
                'a', {'href': lambda x: x and '/genres/' in x}
            )
            for g in genre_tags:
                genre_name = g.text.strip()
                if (
                        genre_name
                        and genre_name not in genres
                        and genre_name.lower() != 'genres'
                ):
                    genres.append(genre_name)

            book_data = {
                'url': url,
                'title': title,
                'author': author,
                'description': description,
                'genres': ', '.join(genres) if genres else 'No genres',
            }

            df_single = pd.DataFrame([book_data])
            file_exists = os.path.exists(csv_file)

            df_single.to_csv(
                csv_file,
                mode='a',
                header=not file_exists,
                index=False,
                encoding='utf-8',
            )
            saved_count += 1
            print(f' Saved to CSV: {title}')

        except Exception as e:
            print(f'An error occurred while processing {url}: {e}')

        time.sleep(random.uniform(*BOOK_DELAY_RANGE))

    return saved_count


if __name__ == '__main__':
    driver = setup_driver()

    try:
        urls = fetch_book_urls(driver, pages_to_scrape=100)

        if urls:
            existing_urls = load_existing_urls(CSV_FILE)
            new_urls = [u for u in urls if u not in existing_urls]

            print(
                f'Found {len(urls)} links. Skipped {len(urls) - len(new_urls)}'
                f' existing ones. To download: {len(new_urls)}\n'
            )

            if new_urls:
                saved_count = scrape_book_details(
                    driver, new_urls, CSV_FILE, limit=10000
                )
                print(f'\n--- FINISHED --- Successfully scraped {saved_count} new books.')
            else:
                print('All collected books already exist in the CSV file.')

    finally:
        driver.quit()