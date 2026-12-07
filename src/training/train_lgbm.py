"""Train one-vs-rest LightGBM.  python src/training/train_lgbm.py [--features tfidf|embeddings|all]"""

from lightgbm import LGBMClassifier

from goodreads_text_mining.ml.common import run_training_cli


def build_estimator():
    return LGBMClassifier(
        class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1, max_depth=50
    )


if __name__ == "__main__":
    run_training_cli("lightgbm", build_estimator)
