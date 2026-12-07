"""Shared helpers for the genre-classification pipeline (TF-IDF and embeddings).

Everything that must be identical between the two feature types lives here:
the dataset de-duplication, the train/val/test split, loading/saving of the
splits, and the way model scores are turned into label predictions.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, hamming_loss
from sklearn.multioutput import MultiOutputClassifier

from goodreads_text_mining.config import BASE_DIR, DATA_DIR, PROCESSED_DATA_DIR

RANDOM_STATE = 42
SPLIT_NAMES = ("train", "val", "test")

ML_READY_CSV = PROCESSED_DATA_DIR / "ml_ready_books.csv"
SPLITS_FILE = DATA_DIR / "splits.csv"  # url -> train/val/test, shared by all feature types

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

# slug (file name of the saved model) -> display name
MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "linear_svc": "Linear SVC",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
}


@dataclass(frozen=True)
class FeatureSet:
    name: str
    splits_dir: Path  # X_{split}_{suffix}.pkl and y_{split}.csv
    models_dir: Path
    reports_dir: Path
    suffix: str


FEATURE_SETS = {
    "tfidf": FeatureSet(
        name="tfidf",
        splits_dir=DATA_DIR / "ml_ready",
        models_dir=BASE_DIR / "models",
        reports_dir=BASE_DIR / "reports" / "tfidf",
        suffix="tfidf",
    ),
    "embeddings": FeatureSet(
        name="embeddings",
        splits_dir=DATA_DIR / "ml_ready_embeddings",
        models_dir=BASE_DIR / "models_embeddings",
        reports_dir=BASE_DIR / "reports" / "embeddings",
        suffix="emb",
    ),
}


# --------------------------------------------------------------------------
# Dataset + split
# --------------------------------------------------------------------------
def _normalize(text) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def load_dataset() -> pd.DataFrame:
    """Load the ML-ready books and drop duplicates *before* splitting.

    Goodreads lists the same book under several editions (different URLs,
    slightly different blurbs). If such editions land in different splits the
    test set is no longer unseen, so duplicates are removed by normalized
    description and by normalized (title, author).
    """
    df = pd.read_csv(ML_READY_CSV)
    df["description"] = df["description"].fillna("").astype(str)
    n_start = len(df)

    df = df[df["description"].str.strip() != ""]
    df = df[~df["description"].map(_normalize).duplicated()]
    book_key = df["title"].map(_normalize) + "|" + df["author"].map(_normalize)
    df = df[~book_key.duplicated()]
    df = df.reset_index(drop=True)

    print(f"Dataset: {len(df)} books ({n_start - len(df)} duplicates/empty removed)")
    return df


def _make_split(df: pd.DataFrame) -> pd.Series:
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    y = df[GENRE_COLUMNS].to_numpy()
    idx = np.arange(len(df))

    # 70% train / 30% temp
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=0.30, random_state=RANDOM_STATE
    )
    train_idx, temp_idx = next(splitter.split(idx, y))

    # temp -> 15% val / 15% test
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=0.50, random_state=RANDOM_STATE
    )
    val_rel, test_rel = next(splitter.split(temp_idx, y[temp_idx]))

    labels = np.full(len(df), "", dtype=object)
    labels[train_idx] = "train"
    labels[temp_idx[val_rel]] = "val"
    labels[temp_idx[test_rel]] = "test"
    if (labels == "").any():
        raise RuntimeError("Some rows were not assigned to any split.")
    return pd.Series(labels, index=df.index, name="split")


def get_splits(df: pd.DataFrame, resplit: bool = False) -> pd.Series:
    """Return the split label of every row, creating and saving it once.

    The mapping is stored in data/splits.csv so TF-IDF and embeddings are
    always trained and evaluated on exactly the same books.
    """
    if SPLITS_FILE.exists() and not resplit:
        saved = pd.read_csv(SPLITS_FILE).drop_duplicates("url").set_index("url")["split"]
        if set(saved.index) != set(df["url"]):
            raise RuntimeError(
                f"{SPLITS_FILE} does not match the current dataset (data or "
                "de-duplication changed). Re-run the TF-IDF preparation with "
                "--resplit to create a new split, then re-run the embeddings."
            )
        return df["url"].map(saved).rename("split")

    split = _make_split(df)
    SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"url": df["url"], "split": split}).to_csv(SPLITS_FILE, index=False)
    sizes = split.value_counts()
    print(f"New split saved to {SPLITS_FILE}: " + ", ".join(f"{s}={sizes[s]}" for s in SPLIT_NAMES))
    return split


def save_split_labels(fs: FeatureSet, df: pd.DataFrame, split: pd.Series) -> None:
    fs.splits_dir.mkdir(parents=True, exist_ok=True)
    for name in SPLIT_NAMES:
        df.loc[split == name, GENRE_COLUMNS].to_csv(fs.splits_dir / f"y_{name}.csv", index=False)


def save_split_features(fs: FeatureSet, name: str, X) -> None:
    fs.splits_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(X, fs.splits_dir / f"X_{name}_{fs.suffix}.pkl")


def load_split(fs: FeatureSet, name: str):
    X = joblib.load(fs.splits_dir / f"X_{name}_{fs.suffix}.pkl")
    y = pd.read_csv(fs.splits_dir / f"y_{name}.csv")[GENRE_COLUMNS].to_numpy()
    if X.shape[0] != len(y):
        raise RuntimeError(f"{name}: {X.shape[0]} feature rows but {len(y)} label rows.")
    return X, y


# --------------------------------------------------------------------------
# Scores, thresholds, metrics
# --------------------------------------------------------------------------
def get_scores(model: MultiOutputClassifier, X) -> np.ndarray:
    """Per-label scores in [0, 1], shape (n_samples, n_labels).

    Uses predict_proba when the base estimator has it, otherwise a sigmoid of
    decision_function (LinearSVC). MultiOutputClassifier itself exposes
    neither decision_function nor, for LinearSVC, predict_proba, so the base
    estimators must be queried directly.
    """
    columns = []
    for est in model.estimators_:
        if hasattr(est, "predict_proba"):
            proba = est.predict_proba(X)
            classes = list(est.classes_)
            columns.append(proba[:, classes.index(1)] if 1 in classes else np.zeros(X.shape[0]))
        elif hasattr(est, "decision_function"):
            columns.append(1.0 / (1.0 + np.exp(-est.decision_function(X))))
        else:
            raise TypeError(f"{type(est).__name__} has neither predict_proba nor decision_function")
    return np.column_stack(columns)


def tune_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Global threshold that maximises micro-F1. Call with VALIDATION data only."""
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.round(np.arange(0.05, 0.951, 0.01), 2):
        f1 = f1_score(y_true, (scores >= thr).astype(int), average="micro", zero_division=0)
        if f1 > best_f1:
            best_thr, best_f1 = float(thr), float(f1)
    return best_thr, best_f1


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "F1-Micro": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "F1-Macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Hamming Loss": hamming_loss(y_true, y_pred),
    }


# --------------------------------------------------------------------------
# Training / CLI helpers
# --------------------------------------------------------------------------
def resolve_feature_sets(choice: str) -> list[FeatureSet]:
    return list(FEATURE_SETS.values()) if choice == "all" else [FEATURE_SETS[choice]]


def feature_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--features",
        choices=[*FEATURE_SETS, "all"],
        default="all",
        help="which feature type to use (default: all)",
    )
    return parser


def train_and_validate(slug: str, build_estimator, fs: FeatureSet) -> None:
    """Fit on TRAIN, report on VALIDATION. The test split is never touched here."""
    name = MODEL_NAMES[slug]
    X_train, y_train = load_split(fs, "train")
    X_val, y_val = load_split(fs, "val")

    print(f"Training {name} on {fs.name} features ({X_train.shape[0]} train rows)...")
    model = MultiOutputClassifier(build_estimator())
    model.fit(X_train, y_train)

    metrics = compute_metrics(y_val, model.predict(X_val))
    print(
        f"[{name} | {fs.name} - Validation] "
        f"F1-Micro: {metrics['F1-Micro']:.4f} | F1-Macro: {metrics['F1-Macro']:.4f} | "
        f"Hamming: {metrics['Hamming Loss']:.4f}"
    )

    fs.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, fs.models_dir / f"{slug}.pkl")
    pd.DataFrame([{"Model": name, "Features": fs.name, **metrics}]).to_csv(
        fs.models_dir / f"metrics_{slug}.csv", index=False
    )


def run_training_cli(slug: str, build_estimator) -> None:
    args = feature_arg_parser(f"Train {MODEL_NAMES[slug]}").parse_args()
    for fs in resolve_feature_sets(args.features):
        train_and_validate(slug, build_estimator, fs)
