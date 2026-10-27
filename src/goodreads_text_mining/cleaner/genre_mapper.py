import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from goodreads_text_mining.config import CLEAN_CSV_FILE, PROCESSED_DATA_DIR

ML_READY_CSV_FILE = PROCESSED_DATA_DIR / "ml_ready_books.csv"


def process_genres(genre_string: str) -> list[str]:
    if not isinstance(genre_string, str) or not genre_string.strip():
        return []

    misleading_tags = {
        "audiobook", "ebooks", "novels", "novella", "comics",
        "graphic novels comics", "picture books", "chapter books",
        "comic book", "comic strips", "book club", "oprah book club",
        "school", "read for school", "boarding school", "banned books",
        "storytime", "summer reads", "beach reads", "vacation reads",
        "harry potter", "percy jackson", "star wars", "batman", "dc comics",
        "dragonlance", "outlander", "agatha christie", "bret easton ellis",
        "colleen hoover", "jane austen", "hugo awards", "nobel prize",
        "amazon", "strong female", "strong female lead",
        "erotica genre definition according to goodreads",
        "https://www.goodreads.com/genres/star...",
        "young adult", "adult", "new adult", "childrens", "middle grade",
        "fiction", "nonfiction", "literature", "classics", "poetry"
    }

    macro_mapping = {
        "fantasy": ["fantasy", "high fantasy", "epic fantasy", "urban fantasy", "magic", "witches", "dragons", "fae",
                    "fairies", "mythology", "paranormal", "supernatural", "mermaids", "shapeshifters", "angels",
                    "demons", "vampires", "werewolves", "ghosts", "romantasy"],
        "science_fiction": ["science fiction", "dystopia", "cyberpunk", "steampunk", "space opera", "aliens",
                            "time travel", "post apocalyptic", "robots", "apocalyptic", "speculative fiction"],
        "romance": ["romance", "contemporary romance", "historical romance", "chick lit", "dark romance",
                    "enemies to lovers", "friends to lovers", "erotica", "smut", "fake dating", "sports romance",
                    "love story"],
        "mystery_thriller": ["mystery", "thriller", "crime", "suspense", "detective", "murder mystery",
                             "mystery thriller", "espionage", "spy thriller", "legal thriller", "noir",
                             "psychological thriller"],
        "horror": ["horror", "gothic", "zombies", "splatterpunk", "macabre", "dark", "dark academia"],
        "historical": ["historical fiction", "historical", "world war ii", "civil war", "medieval", "victorian",
                       "19th century", "20th century", "alternate history", "westerns"],
        "contemporary_literary": ["contemporary", "realistic fiction", "drama", "coming of age", "literary fiction",
                                  "family drama", "humor", "comedy", "satire"],
        "informational": ["memoir", "biography", "autobiography", "history", "true crime", "science", "philosophy",
                          "psychology", "self help", "business", "economics", "politics", "religion", "spirituality"]
    }

    reverse_mapping = {}
    for macro, subs in macro_mapping.items():
        for sub in subs:
            reverse_mapping[sub] = macro

    raw_genres = [g.strip().lower() for g in genre_string.split(",")]
    cleaned = [g for g in raw_genres if g not in misleading_tags and g]

    macro_genres = set()
    for g in cleaned:
        if g in reverse_mapping:
            macro_genres.add(reverse_mapping[g])

    return list(macro_genres)


def prepare_ml_dataset(input_path, output_path):
    print(f"Loading cleaned data from {input_path}...")
    df = pd.read_csv(input_path)

    initial_count = len(df)

    df['macro_genres'] = df['genres'].apply(process_genres)
    df = df[df['macro_genres'].map(len) > 0].copy()

    mlb = MultiLabelBinarizer()
    genre_matrix = mlb.fit_transform(df['macro_genres'])

    genre_df = pd.DataFrame(genre_matrix, columns=mlb.classes_, index=df.index)
    df_final = pd.concat([df[['url', 'title', 'author', 'description']], genre_df], axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(output_path, index=False, encoding='utf-8')

    print(f"Rows retained after dropping genre-less books: {len(df_final)} / {initial_count}")
    print(f"Identified Macro-Genres: {list(mlb.classes_)}")
    print(f"ML dataset saved to {output_path}")


if __name__ == "__main__":
    prepare_ml_dataset(CLEAN_CSV_FILE, ML_READY_CSV_FILE)