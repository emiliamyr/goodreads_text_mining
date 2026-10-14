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
- **Anti-Scraping Mitigation**:
  - Uses `requests.Session` to maintain cookies across requests.
  - Custom browser header impersonation (User-Agent, Sec-Ch-Ua, Referer).
  - Randomized request delays (`time.sleep`) to respect server limits.
  - Built-in retry handling for HTTP `202` challenge responses.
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
1. **Fetch Book Links**: Collects URLs from page 1 of the Goodreads list (~100 links).
2. **Extract Book Details**: Scrapes details for a specified limit of books (default set to 15).
3. **Save Output**: Generates `goodreads_test_results.csv` in the root folder containing the collected dataset.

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
- **Change delay intervals**: Adjust `time.sleep(random.uniform(min, max))` in `fetch_book_urls` and `scrape_book_details` to change scraping speeds.

---

## License

This project is open-source and available under the [MIT License](LICENSE).