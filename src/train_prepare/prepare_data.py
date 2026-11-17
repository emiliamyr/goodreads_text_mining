import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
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
    
    X = df['description']
    y = df[GENRE_COLUMNS]

    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=15000, stop_words='english', ngram_range=(1, 2), sublinear_tf=True)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.pkl")
    joblib.dump(X_train_tfidf, SPLITS_DIR / "X_train_tfidf.pkl")
    joblib.dump(X_test_tfidf, SPLITS_DIR / "X_test_tfidf.pkl")
    y_train.to_csv(SPLITS_DIR / "y_train.csv", index=False)
    y_test.to_csv(SPLITS_DIR / "y_test.csv", index=False)
    
    print("Data saved and ready for model training.")

if __name__ == "__main__":
    prepare_and_save_data()