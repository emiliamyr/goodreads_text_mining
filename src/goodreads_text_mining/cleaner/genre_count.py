from collections import Counter
import pandas as pd
from goodreads_text_mining.config import CLEAN_CSV_FILE, PROCESSED_DATA_DIR


def analyze_genres(input_path):
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)

    genre_counter = Counter()

    # Zliczanie każdego gatunku po oczyszczeniu z białych znaków
    for genres_str in df["genres"].dropna():
        genres_list = [g.strip().lower() for g in str(genres_str).split(",") if g.strip()]
        genre_counter.update(genres_list)

    # Konwersja do DataFrame dla wygodnego wyświetlenia i zapisu
    stats_df = pd.DataFrame(
        genre_counter.most_common(), columns=["genre", "count"]
    )

    print("\n--- TOP 30 NAJCZĘSTSZYCH GATUNKÓW ---")
    print(stats_df.head(30).to_string(index=False))

    print(f"\nŁącznie unikalnych tagów: {len(stats_df)}")

    # Zapis wyników do pliku do późniejszej analizy
    output_stats_file = PROCESSED_DATA_DIR / "genre_frequencies.csv"
    output_stats_file.parent.mkdir(parents=True, exist_ok=True)
    stats_df.to_csv(output_stats_file, index=False, encoding="utf-8")
    print(f"Pełna lista z ilością powtórzeń została zapisana do: {output_stats_file}")


if __name__ == "__main__":
    analyze_genres(CLEAN_CSV_FILE)