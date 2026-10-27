import pandas as pd
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException
from goodreads_text_mining.config import CSV_FILE, CLEAN_CSV_FILE

DetectorFactory.seed = 0


def is_english(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        return detect(text) == 'en'
    except LangDetectException:
        return False


def clean_data(input_path, output_path):
    print(f"Loading raw data from {input_path}...")
    df = pd.read_csv(input_path)

    initial_count = len(df)
    print(f"Row count before cleaning: {initial_count}")

    df = df.drop_duplicates(subset=['url'], keep='first')

    df = df[df['description'] != "No description"]
    df = df[df['title'] != "No title"]

    df = df.dropna(subset=['title', 'description', 'author'])

    print("Filtering non-English descriptions (this may take a while)...")
    df['is_en'] = df['description'].apply(is_english)
    df = df[df['is_en']]
    df = df.drop(columns=['is_en'])

    df['description'] = df['description'].str.replace(r'\n|\r', ' ', regex=True)
    df['description'] = df['description'].str.replace(r'\s+', ' ', regex=True)
    df['description'] = df['description'].str.strip()

    final_count = len(df)
    print(f"Row count after cleaning: {final_count}")
    print(f"Removed {initial_count - final_count} rows.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"Cleaned data saved to {output_path}")


if __name__ == "__main__":
    clean_data(CSV_FILE, CLEAN_CSV_FILE)