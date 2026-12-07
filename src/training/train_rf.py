"""Train one-vs-rest Random Forest.  python src/training/train_rf.py [--features tfidf|embeddings|all]"""

from sklearn.ensemble import RandomForestClassifier

from goodreads_text_mining.ml.common import run_training_cli


def build_estimator():
    return RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1, max_depth=50
    )


if __name__ == "__main__":
    run_training_cli("random_forest", build_estimator)
