from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROGRESS_DIR = DATA_DIR / "progress"
MODELS_DIR = BASE_DIR / "models"

CSV_FILE = RAW_DATA_DIR / "goodreads_books_raw.csv"
CLEAN_CSV_FILE = PROCESSED_DATA_DIR / "clean_books.csv"
PROGRESS_FILE = PROGRESS_DIR / "goodreads_progress.json"
MODEL_FILE = MODELS_DIR / "genre_classifier.pkl"

BASE_URL = "https://www.goodreads.com"
LIST_URL = f"{BASE_URL}/list/show/1.Best_Books_Ever"
MAX_RETRIES = 4
LIST_DELAY_RANGE = (0.0, 3.0)
BOOK_DELAY_RANGE = (2.0, 5.0)
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)