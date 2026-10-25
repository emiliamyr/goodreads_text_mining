import time
from selenium import webdriver
from selenium.common.exceptions import WebDriverException
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

from goodreads_text_mining.config import MAX_RETRIES, USER_AGENT


def setup_driver() -> webdriver.Chrome:
    """Initializes a headless Chrome browser mimicking a real user."""
    options = webdriver.ChromeOptions()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument(f"user-agent={USER_AGENT}")

    return webdriver.Chrome(
        service=Service(ChromeDriverManager().install()), options=options
    )


def fetch_with_retry(
    driver: webdriver.Chrome,
    url: str,
    wait_time: float = 5.0,
    max_retries: int = MAX_RETRIES,
) -> str | None:
    """Fetch a page using Selenium with exponential backoff."""
    for attempt in range(max_retries):
        try:
            driver.get(url)
            time.sleep(wait_time)
            return driver.page_source
        except WebDriverException as e:
            if attempt == max_retries - 1:
                print(f"Failed to fetch page after {max_retries} attempts: {e}")
                return None

            backoff_time = min(60, 10 * (2**attempt))
            print(f"Request failed. Waiting {backoff_time}s before retry...")
            time.sleep(backoff_time)

    return None