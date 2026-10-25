import json
import os
from pathlib import Path
import pandas as pd


def load_progress(file_path: Path) -> dict:
    if not file_path.exists():
        return {"completed_list_pages": [], "book_urls": []}
    try:
        with open(file_path, encoding="utf-8") as progress_file:
            progress = json.load(progress_file)
    except (OSError, json.JSONDecodeError) as e:
        print(f"Failed to read progress file {file_path}: {e}")
        return {"completed_list_pages": [], "book_urls": []}

    completed_pages = progress.get("completed_list_pages", [])
    book_urls = progress.get("book_urls", [])
    if not isinstance(completed_pages, list) or not isinstance(book_urls, list):
        return {"completed_list_pages": [], "book_urls": []}
    return {"completed_list_pages": completed_pages, "book_urls": book_urls}


def save_progress(file_path: Path, progress: dict) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = file_path.with_suffix(".tmp")
    try:
        with open(temporary_file, "w", encoding="utf-8") as progress_file:
            json.dump(progress, progress_file, indent=2)
        os.replace(temporary_file, file_path)
    except OSError as e:
        print(f"Failed to save progress file {file_path}: {e}")


def load_existing_urls(file_path: Path) -> set[str]:
    if file_path.exists():
        try:
            df_existing = pd.read_csv(file_path)
            if "url" in df_existing.columns:
                return set(df_existing["url"].dropna())
        except Exception as e:
            print(f"Failed to read file {file_path}: {e}")
    return set()


def append_book_to_csv(book_data: dict, file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    df_single = pd.DataFrame([book_data])
    file_exists = file_path.exists()

    df_single.to_csv(
        file_path,
        mode="a",
        header=not file_exists,
        index=False,
        encoding="utf-8",
    )