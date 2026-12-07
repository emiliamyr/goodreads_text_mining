"""Train one-vs-rest Linear SVC.  python src/training/train_svc.py [--features tfidf|embeddings|all]"""

from sklearn.svm import LinearSVC

from goodreads_text_mining.ml.common import run_training_cli


def build_estimator():
    return LinearSVC(max_iter=1000, class_weight="balanced", random_state=42)


if __name__ == "__main__":
    run_training_cli("linear_svc", build_estimator)
