# Goodreads Text Mining

A Python-based web scraper designed to collect book metadata from Goodreads lists. The scraper gathers titles, authors, descriptions, and genres, then appends the results to a structured CSV file.

---

## Features

- **Two-Phase Extraction Architecture**:
  - **Phase 1**: Scrapes book links from curated Goodreads lists (e.g., *Best Books Ever*).
  - **Phase 2**: Navigates to individual book pages to extract detailed metadata.
- **Data Extracted**:
  - Book URL
  - Title
  - Author
  - Full Description
  - Genres / Categories
- **Request pacing and retry handling**:
  - Uses a headless Chrome browser through Selenium.
  - Sends a browser-like user agent.
  - Uses long randomized delays between requests.
  - Retries failed browser requests with exponential backoff.
- **Resumable progress**:
  - Saves successfully fetched list pages and discovered book URLs to `goodreads_progress.json`.
  - Does not request list pages already stored in the progress file.
  - Stops the detail phase after an unsuccessful fetch so the next run can resume later.
- **Data Export**: Cleans and outputs scraped data directly to a `.csv` file using `pandas`.

---

## Tech Stack

- **Python 3.13+**
- **[Selenium](https://www.selenium.dev/)** – Headless browser automation.
- **[undetected-chromedriver](https://github.com/ultrafunkamsterdam/undetected-chromedriver)** – Chrome driver support.
- **[webdriver-manager](https://github.com/SergeyPirogov/webdriver_manager)** – ChromeDriver installation and management.
- **[BeautifulSoup4](https://www.crummy.com/software/BeautifulSoup/bs4/doc/)** – Parsing HTML DOM tree.
- **[pandas](https://pandas.pydata.org/)** – Data manipulation and CSV export.

---

## Project Structure

```text
goodreads_text_mining/
├── data/
│   ├── progress/
│   │   └── goodreads_progress.json       # Cached list pages and discovered book URLs
│   └── raw/
│       └── goodreads_books_raw.csv       # Scraped book data
├── src/
│   └── goodreads_text_mining/
│       ├── __init__.py
│       ├── config.py                     # Paths, URLs, delays, retries, and user agent
│       └── scraper/
│           ├── __init__.py
│           ├── __main__.py               # Console entry point
│           ├── driver.py                 # Headless Chrome setup and page fetching
│           ├── parser.py                 # Goodreads HTML parsing and data extraction
│           ├── runner.py                 # Two-phase scraping workflow
│           └── storage.py                # Progress and CSV file persistence
├── pyproject.toml                         # Project metadata and dependencies
├── uv.lock                                # Locked dependency versions
└── README.md
```

The `data/processed/` and `models/` directories are defined as future output
locations in `config.py`, but are not created by the scraper yet.

---

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/emiliamyr/goodreads_text_mining.git
   cd goodreads_text_mining
   ```

2. **Create and activate a virtual environment** (optional but recommended):
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install the project and dependencies**:
   ```bash
   pip install -e .
   ```

   If you use `uv`, install the locked dependencies with:
   ```bash
   uv sync
   ```

   A local Chrome or Chromium installation is required. `webdriver-manager`
   downloads a compatible ChromeDriver when the scraper starts.

---

## Usage

Run the installed console command:

```bash
scrape-books
```

### Script Workflow:
1. **Fetch Book Links**: Collects URLs from the first 20 pages of the Goodreads list.
2. **Extract Book Details**: Scrapes up to 10,000 newly discovered books per run.
3. **Save Output**: Appends the collected dataset to `data/raw/goodreads_books_raw.csv`.

The scraper stores progress in `data/progress/goodreads_progress.json`. Keep
this file between runs to resume without downloading the same list pages again.
Delete it only if you intentionally want to rebuild the list-page cache.

---

## Output Example

The resulting CSV file (`data/raw/goodreads_books_raw.csv`) includes the following columns:

| url | title | author | description | genres |
| :--- | :--- | :--- | :--- | :--- |
| `https://www.goodreads.com/book/show/2767052...` | The Hunger Games | Suzanne Collins | Could you survive on your own in the wild... | Young Adult, Fiction, Dystopian, Fantasy |

---

## Configuration & Customization

You can adjust scraping settings in `src/goodreads_text_mining/config.py` and
the arguments passed from `src/goodreads_text_mining/scraper/__main__.py`:

- **Change list page count**:
  ```python
  urls = fetch_book_urls(driver, pages_to_scrape=3)  # Scrape 3 list pages
  ```
- **Change number of detailed book pages to scrape**:
  ```python
  saved_count = scrape_book_details(driver, new_urls, limit=50)
  ```
- **Change request pacing**: Adjust `LIST_DELAY_RANGE` and `BOOK_DELAY_RANGE`
  in `config.py`. Slower pacing reduces the likelihood of temporary server
  challenges.
- **Change retry behavior**: Adjust `MAX_RETRIES` in `config.py`.

---

## License

This project is open-source and available under the [MIT License](LICENSE).