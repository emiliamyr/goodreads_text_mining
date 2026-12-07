"""Train one-vs-rest Logistic Regression.  python src/training/train_logreg.py [--features tfidf|embeddings|all]"""

from sklearn.linear_model import LogisticRegression

from goodreads_text_mining.ml.common import run_training_cli


def build_estimator():
    return LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=42)


if __name__ == "__main__":
    run_training_cli("logistic_regression", build_estimator)
