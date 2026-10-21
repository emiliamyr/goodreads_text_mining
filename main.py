import os
import random
import time
import json
import pandas as pd
import requests
from bs4 import BeautifulSoup


HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML,'
        ' like Gecko) Chrome/124.0.0.0 Safari/537.36'
    ),
    'Accept': (
        'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8'
    ),
    'Accept-Language': 'en-US,en;q=0.9',
    'Referer': 'https://www.goodreads.com/',
    'Sec-Ch-Ua': '"Chromium";v="124", "Google Chrome";v="124"',
    'Sec-Ch-Ua-Mobile': '?0',
    'Sec-Ch-Ua-Platform': '"Windows"',
    'Sec-Fetch-Dest': 'document',
    'Sec-Fetch-Mode': 'navigate',
    'Sec-Fetch-Site': 'same-origin',
}

BASE_URL = 'https://www.goodreads.com'
CSV_FILE = 'goodreads_test_results.csv'
PROGRESS_FILE = 'goodreads_progress.json'
REQUEST_TIMEOUT = 30
MAX_RETRIES = 4
LIST_DELAY_RANGE = (10.0, 20.0)
BOOK_DELAY_RANGE = (15.0, 30.0)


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
    print(f'Invalid progress file {file_path}; starting with empty progress.')
    return {'completed_list_pages': [], 'book_urls': []}

  return {
      'completed_list_pages': completed_pages,
      'book_urls': book_urls,
  }


def save_progress(file_path, progress):
  temporary_file = f'{file_path}.tmp'
  try:
    with open(temporary_file, 'w', encoding='utf-8') as progress_file:
      json.dump(progress, progress_file, indent=2)
    os.replace(temporary_file, file_path)
  except OSError as e:
    print(f'Failed to save progress file {file_path}: {e}')


def fetch_book_urls(session, pages_to_scrape=9):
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

    response = fetch_with_retry(session, url)
    if response is None:
      print(
          f'Error fetching page {page}. Progress saved; stop and retry later.'
      )
      break

    soup = BeautifulSoup(response.content, 'html.parser')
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


def fetch_with_retry(session, url, max_retries=MAX_RETRIES):
  """Fetch a page while backing off for temporary or challenge responses."""
  for attempt in range(max_retries):
    try:
      response = session.get(
          url,
          headers=HEADERS,
          timeout=REQUEST_TIMEOUT,
      )
    except requests.RequestException as e:
      if attempt == max_retries - 1:
        print(f'Failed to fetch page after {max_retries} attempts: {e}')
        return None

      wait_time = min(60, 10 * (2 ** attempt))
      print(
          f'Request failed ({e}). Waiting {wait_time}s before retry...'
      )
      time.sleep(wait_time)
      continue

    if response.status_code == 200:
      return response

    if response.status_code in (202, 429, 503):
      retry_after = response.headers.get('Retry-After')
      if retry_after and retry_after.isdigit():
        wait_time = min(60, int(retry_after))
      else:
        wait_time = min(60, 10 * (2 ** attempt))

      if attempt < max_retries - 1:
        print(
            f'Received {response.status_code}. Waiting {wait_time}s before'
            ' retry...'
        )
        time.sleep(wait_time)
        continue

    print(f'Failed to fetch page (Status: {response.status_code}).')
    return None

  print(f'Failed after {max_retries} attempts: {url}')
  return None


def load_existing_urls(file_path):
  """Reads the existing CSV file and returns a set of previously saved book URLs."""
  if os.path.exists(file_path):
    try:
      df_existing = pd.read_csv(file_path)
      if 'url' in df_existing.columns:
        return set(df_existing['url'].dropna())
    except Exception as e:
      print(f'Failed to read file {file_path}: {e}')
  return set()


def scrape_book_details(session, book_urls, csv_file, limit=1000):
  print(f'--- PHASE 2: Fetching details for up to {limit} books ---')

  saved_count = 0

  for idx, url in enumerate(book_urls[:limit], start=1):
    print(f'[{idx}/{limit}] Scraping: {url}')

    try:
      response = fetch_with_retry(session, url)

      if response is None:
        print(
            'Stopping after unsuccessful fetch. Already saved books remain in'
            ' the CSV; run the script later to resume.'
        )
        break

      soup = BeautifulSoup(response.content, 'html.parser')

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
  
  session = requests.Session()
  urls = fetch_book_urls(session, pages_to_scrape=9)

  if urls:
    existing_urls = load_existing_urls(CSV_FILE)

    new_urls = [u for u in urls if u not in existing_urls]
    print(
        f'Found {len(urls)} links. Skipped {len(urls) - len(new_urls)}'
        f' existing ones. To download: {len(new_urls)}\n'
    )

    if new_urls:
      saved_count = scrape_book_details(
          session, new_urls, CSV_FILE, limit=1000
      )
      print(
          f'\n--- FINISHED --- Successfully scraped and saved {saved_count} new'
          ' books.'
      )
    else:
      print('All collected books already exist in the CSV file.')