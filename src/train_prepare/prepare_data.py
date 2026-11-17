import pandas as pd
import joblib
from pathlib import Path
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_PATH = Path("data/processed/ml_ready_books.csv")
SPLITS_DIR = Path("data/ml_ready")
MODEL_DIR = Path("models")

GENRE_COLUMNS = [
    'contemporary_literary', 'fantasy', 'historical', 'horror', 
    'informational', 'mystery_thriller', 'romance', 'science_fiction'
]

def prepare_and_save_data():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    df['description'] = df['description'].fillna("")
    
    # Upewniamy się, że nie ma duplikatów po opisie
    df = df.drop_duplicates(subset=['description']).reset_index(drop=True)
    
    X = df['description'].values
    y = df[GENRE_COLUMNS].values

    print("Splitting data into Train (70%), Validation (15%), and Test (15%) with multi-label stratification...")
    
    # Krok 1: Oddzielenie zbioru treningowego (70%) od puli tymczasowej (30%)
    msss1 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    for train_idx, temp_idx in msss1.split(X, y):
        X_train, X_temp = X[train_idx], X[temp_idx]
        y_train, y_temp = y[train_idx], y[temp_idx]

    # Krok 2: Podział puli tymczasowej (30%) na Validation (15%) i Test (15%) -> czyli 50/50 z tych 30%
    msss2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    for val_idx, test_idx in msss2.split(X_temp, y_temp):
        X_val, X_test = X_temp[val_idx], X_temp[test_idx]
        y_val, y_test = y_temp[val_idx], y_temp[test_idx]

    print(f" -> Liczność zbiorów: Train={len(X_train)}, Validation={len(X_val)}, Test={len(X_test)}")

    print("Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=15000, stop_words='english', ngram_range=(1, 2), sublinear_tf=True)
    
    # Uczymy słownik wyłącznie na X_train!
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)
    X_test_tfidf = vectorizer.transform(X_test)

    print("Saving vectorizer and splits...")
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.pkl")
    
    joblib.dump(X_train_tfidf, SPLITS_DIR / "X_train_tfidf.pkl")
    joblib.dump(X_val_tfidf, SPLITS_DIR / "X_val_tfidf.pkl")
    joblib.dump(X_test_tfidf, SPLITS_DIR / "X_test_tfidf.pkl")
    
    pd.DataFrame(y_train, columns=GENRE_COLUMNS).to_csv(SPLITS_DIR / "y_train.csv", index=False)
    pd.DataFrame(y_val, columns=GENRE_COLUMNS).to_csv(SPLITS_DIR / "y_val.csv", index=False)
    pd.DataFrame(y_test, columns=GENRE_COLUMNS).to_csv(SPLITS_DIR / "y_test.csv", index=False)
    
    print("Data preparation completed successfully!")

if __name__ == "__main__":
    prepare_and_save_data()