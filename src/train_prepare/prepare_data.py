"""Build TF-IDF features for the train / validation / test splits.

Run from anywhere:  python src/train_prepare/prepare_data.py [--resplit]

The split itself is created once (data/splits.csv) and shared with the
embeddings pipeline. The TF-IDF vocabulary and IDF weights are learned on the
TRAIN split only and merely applied to validation and test.
"""

import argparse

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

from goodreads_text_mining.ml.common import (
    FEATURE_SETS,
    SPLIT_NAMES,
    get_splits,
    load_dataset,
    save_split_features,
    save_split_labels,
)


def prepare_and_save_data(resplit: bool = False) -> None:
    fs = FEATURE_SETS["tfidf"]

    print("Loading data...")
    df = load_dataset()
    split = get_splits(df, resplit=resplit)
    texts = {name: df.loc[split == name, "description"] for name in SPLIT_NAMES}
    print(" -> " + ", ".join(f"{name}={len(texts[name])}" for name in SPLIT_NAMES))

    print("Vectorizing text with TF-IDF (fit on train only)...")
    vectorizer = TfidfVectorizer(
        max_features=15000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True
    )
    features = {"train": vectorizer.fit_transform(texts["train"])}
    features["val"] = vectorizer.transform(texts["val"])
    features["test"] = vectorizer.transform(texts["test"])

    print("Saving vectorizer and splits...")
    fs.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, fs.models_dir / "tfidf_vectorizer.pkl")
    for name in SPLIT_NAMES:
        save_split_features(fs, name, features[name])
    save_split_labels(fs, df, split)

    print("Data preparation completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resplit", action="store_true", help="create a new train/val/test split")
    prepare_and_save_data(resplit=parser.parse_args().resplit)
