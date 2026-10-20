import os
import random
import time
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


def fetch_book_urls(session, pages_to_scrape=1):
  print('--- PHASE 1: Collecting book links ---')
  book_links = []
  list_url = 'https://www.goodreads.com/list/show/1.Best_Books_Ever'

  for page in range(1, pages_to_scrape + 1):
    url = f'{list_url}?page={page}'
    print(f'Fetching list - page {page}...')

    response = session.get(url, headers=HEADERS)
    if response.status_code != 200:
      print(f'Error fetching page {page}: Status {response.status_code}')
      continue

    soup = BeautifulSoup(response.content, 'html.parser')
    title_tags = soup.find_all('a', class_='bookTitle')

    for tag in title_tags:
      href = tag.get('href')
      if href:
        full_url = BASE_URL + href
        book_links.append(full_url)

    time.sleep(random.uniform(2.0, 4.0))

  print(f'Total links collected: {len(book_links)}\n')
  return book_links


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


def scrape_book_details(session, book_urls, limit=50):
  print(f'--- PHASE 2: Fetching details for up to {limit} books ---')
  books_data = []

  for idx, url in enumerate(book_urls[:limit], start=1):
    print(f'[{idx}/{limit}] Scraping: {url}')

    try:
      response = session.get(url, headers=HEADERS)

      if response.status_code == 202:
        print(
            'Received 202 status (rate-limited/challenged). Waiting 5s to'
            ' retry...'
        )
        time.sleep(5)
        response = session.get(url, headers=HEADERS)

      if response.status_code != 200:
        print(
            f'Failed to fetch page (Status: {response.status_code}). Skipping.'
        )
        continue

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

      books_data.append({
          'url': url,
          'title': title,
          'author': author,
          'description': description,
          'genres': ', '.join(genres) if genres else 'No genres',
      })

    except Exception as e:
      print(f'An error occurred while processing {url}: {e}')

    time.sleep(random.uniform(3.0, 5.0))

  return books_data


if __name__ == '__main__':
  session = requests.Session()
  urls = fetch_book_urls(session, pages_to_scrape=1)

  if urls:
    existing_urls = load_existing_urls(CSV_FILE)

    new_urls = [u for u in urls if u not in existing_urls]
    print(
        f'Found {len(urls)} links. Skipped {len(urls) - len(new_urls)}'
        f' existing ones. To download: {len(new_urls)}\n'
    )

    if new_urls:
      scraped_data = scrape_book_details(session, new_urls, limit=15)

      if scraped_data:
        df_new = pd.DataFrame(scraped_data)
        print('\n--- SCRAPED NEW DATA ---')
        print(df_new[['title', 'author', 'genres']].to_string())

        file_exists = os.path.exists(CSV_FILE)
        df_new.to_csv(
            CSV_FILE,
            mode='a',
            header=not file_exists,
            index=False,
            encoding='utf-8',
        )
        print(f"\nAdded new results to '{CSV_FILE}'.")
      else:
        print('\nFailed to retrieve details for any of the new books.')
    else:
      print('All collected books already exist in the CSV file.')