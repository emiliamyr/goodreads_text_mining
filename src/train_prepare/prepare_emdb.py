from pathlib import Path
import joblib
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

DATA_PATH = Path("data/processed/ml_ready_books.csv")
SPLITS_DIR = Path("data/ml_ready_embeddings")
MODEL_NAME = "BAAI/bge-base-en-v1.5"
MAX_SEQ_LENGTH = 512
BATCH_SIZE = 64
GENRE_COLUMNS = [
    "contemporary_literary",
    "fantasy",
    "historical",
    "horror",
    "informational",
    "mystery_thriller",
    "romance",
    "science_fiction",
]


def prepare_and_save_embeddings():
  SPLITS_DIR.mkdir(parents=True, exist_ok=True)

  print("Loading data...")
  df = pd.read_csv(DATA_PATH)

  # Zabezpieczenie przed ewentualnymi NaN na wypadek zmian w pliku źródłowym
  df["description"] = df["description"].fillna("").astype(str)
  df[GENRE_COLUMNS] = df[GENRE_COLUMNS].fillna(0).astype(int)

  X = df["description"].tolist()
  y = df[GENRE_COLUMNS].values

  print(
      "Splitting data into Train (70%), Validation (15%), and Test (15%) with"
      " multi-label stratification..."
  )

  msss1 = MultilabelStratifiedShuffleSplit(
      n_splits=1, test_size=0.30, random_state=42
  )
  train_idx, temp_idx = next(msss1.split(X, y))

  X_train = [X[i] for i in train_idx]
  X_temp = [X[i] for i in temp_idx]
  y_train, y_temp = y[train_idx], y[temp_idx]

  msss2 = MultilabelStratifiedShuffleSplit(
      n_splits=1, test_size=0.50, random_state=42
  )
  val_idx, test_idx = next(msss2.split(X_temp, y_temp))

  X_val = [X_temp[i] for i in val_idx]
  X_test = [X_temp[i] for i in test_idx]
  y_val, y_test = y_temp[val_idx], y_temp[test_idx]

  print(
      f" -> Liczność zbiorów: Train={len(X_train)},"
      f" Validation={len(X_val)}, Test={len(X_test)}"
  )

  print(f"Encoding descriptions with {MODEL_NAME} (max_seq_length={MAX_SEQ_LENGTH})...")
  emb_model = SentenceTransformer(MODEL_NAME)
  emb_model.max_seq_length = MAX_SEQ_LENGTH

  X_train_emb = emb_model.encode(
      X_train,
      batch_size=BATCH_SIZE,
      show_progress_bar=True,
      normalize_embeddings=True,
  )
  X_val_emb = emb_model.encode(
      X_val,
      batch_size=BATCH_SIZE,
      show_progress_bar=True,
      normalize_embeddings=True,
  )
  X_test_emb = emb_model.encode(
      X_test,
      batch_size=BATCH_SIZE,
      show_progress_bar=True,
      normalize_embeddings=True,
  )

  print("Saving embeddings and splits...")
  joblib.dump(X_train_emb, SPLITS_DIR / "X_train_emb.pkl")
  joblib.dump(X_val_emb, SPLITS_DIR / "X_val_emb.pkl")
  joblib.dump(X_test_emb, SPLITS_DIR / "X_test_emb.pkl")

  pd.DataFrame(y_train, columns=GENRE_COLUMNS).to_csv(
      SPLITS_DIR / "y_train.csv", index=False
  )
  pd.DataFrame(y_val, columns=GENRE_COLUMNS).to_csv(
      SPLITS_DIR / "y_val.csv", index=False
  )
  pd.DataFrame(y_test, columns=GENRE_COLUMNS).to_csv(
      SPLITS_DIR / "y_test.csv", index=False
  )

  print("Embedding data preparation completed successfully!")


if __name__ == "__main__":
  prepare_and_save_embeddings()