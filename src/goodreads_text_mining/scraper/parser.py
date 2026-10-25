from bs4 import BeautifulSoup
from goodreads_text_mining.config import BASE_URL


def clean_soup(soup: BeautifulSoup) -> BeautifulSoup:
    """Removes non-essential tags to speed up parsing and reduce noise."""
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return soup


def parse_list_page_urls(page_source: str) -> list[str]:
    """Extracts book links from a list page."""
    soup = BeautifulSoup(page_source, "html.parser")
    title_tags = soup.find_all("a", class_="bookTitle")

    urls = []
    for tag in title_tags:
        href = tag.get("href")
        if href:
            urls.append(BASE_URL + href)
    return urls


def parse_book_details(page_source: str, url: str) -> dict[str, str]:
    """Parses individual book metadata from raw HTML source."""
    soup = BeautifulSoup(page_source, "html.parser")
    soup = clean_soup(soup)

    title_tag = soup.find("h1", {"data-testid": "bookTitle"})
    title = title_tag.text.strip() if title_tag else "No title"

    author_tag = soup.find("span", {"class": "ContributorLink__name"})
    author = author_tag.text.strip() if author_tag else "No author"

    description_tag = soup.find("div", {"data-testid": "description"})
    description = (
        description_tag.text.strip() if description_tag else "No description"
    )

    genres = []
    genre_tags = soup.find_all("a", {"href": lambda x: x and "/genres/" in x})
    for g in genre_tags:
        genre_name = g.text.strip()
        if (
            genre_name
            and genre_name not in genres
            and genre_name.lower() != "genres"
        ):
            genres.append(genre_name)

    return {
        "url": url,
        "title": title,
        "author": author,
        "description": description,
        "genres": ", ".join(genres) if genres else "No genres",
    }