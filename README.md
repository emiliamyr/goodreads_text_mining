# Goodreads Web Scraper

A robust Python-based web scraper designed to collect book metadata from Goodreads lists. The tool gathers detailed information about books, including titles, authors, full descriptions, and genre lists, exporting the collected data into a structured CSV file.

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
  - Uses `requests.Session` to maintain cookies across requests.
  - Sends browser-like request headers.
  - Uses long randomized delays between requests.
  - Retries temporary `202`, `429`, and `503` responses with exponential backoff.
  - Applies a request timeout so an unavailable page cannot block the whole run.
- **Resumable progress**:
  - Saves successfully fetched list pages and discovered book URLs to `goodreads_progress.json`.
  - Does not request list pages already stored in the progress file.
  - Stops the detail phase after an unsuccessful fetch so the next run can resume later.
- **Data Export**: Cleans and outputs scraped data directly to a `.csv` file using `pandas`.

---

## Tech Stack

- **Python 3.8+**
- **[requests](https://requests.readthedocs.io/)** – HTTP request handling with session management.
- **[BeautifulSoup4](https://www.crummy.com/software/BeautifulSoup/bs4/doc/)** – Parsing HTML DOM tree.
- **[pandas](https://pandas.pydata.org/)** – Data manipulation and CSV export.

---

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/goodreads-scraper.git
   cd goodreads-scraper
   ```

2. **Create and activate a virtual environment** (optional but recommended):
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install requests beautifulsoup4 pandas
   ```

---

## Usage

Run the scraper script directly:

```bash
python main.py
```

### Script Workflow:
1. **Fetch Book Links**: Collects URLs from the first 9 pages of the Goodreads list.
2. **Extract Book Details**: Scrapes details for up to 20 books per run by default.
3. **Save Output**: Generates `goodreads_test_results.csv` in the root folder containing the collected dataset.

The script creates `goodreads_progress.json` next to the CSV. Keep this file
between runs to resume without downloading the same list pages again. Delete it
only if you intentionally want to rebuild the list-page cache.

---

## Output Example

The resulting CSV file (`goodreads_test_results.csv`) includes the following columns:

| url | title | author | description | genres |
| :--- | :--- | :--- | :--- | :--- |
| `https://www.goodreads.com/book/show/2767052...` | The Hunger Games | Suzanne Collins | Could you survive on your own in the wild... | Young Adult, Fiction, Dystopian, Fantasy |

---

## Configuration & Customization

You can adjust scraping limits directly in `main.py`:

- **Change list page count**:
  ```python
  urls = fetch_book_urls(session, pages_to_scrape=3)  # Scrape 3 list pages (~300 links)
  ```
- **Change number of detailed book pages to scrape**:
  ```python
  scraped_data = scrape_book_details(session, urls, limit=50)  # Scrape first 50 books
  ```
- **Change request pacing**: Adjust `LIST_DELAY_RANGE` and `BOOK_DELAY_RANGE` in `main.py`. Slower pacing reduces the likelihood of temporary server challenges.
- **Change retry behavior**: Adjust `MAX_RETRIES` and `REQUEST_TIMEOUT` in `main.py`.

---

## License

This project is open-source and available under the [MIT License](LICENSE).