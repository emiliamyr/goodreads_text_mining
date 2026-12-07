"""Per-genre report, confusion matrices and (TF-IDF) top words for every model.

Run from anywhere:  python src/evaluation/deap_eval.py [--features tfidf|embeddings|all]

Predictions use the same validation-tuned threshold as evaluate_all.py, so the
numbers here match the benchmark table. Everything is evaluated on TEST.
"""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from goodreads_text_mining.ml.common import (
    GENRE_COLUMNS,
    MODEL_NAMES,
    feature_arg_parser,
    get_scores,
    load_split,
    resolve_feature_sets,
    tune_threshold,
)

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.autolayout": True})


def plot_confusion_matrices(y_test, y_pred, model_name, out_dir, slug) -> None:
    fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(12, 16))
    for idx, (genre, ax) in enumerate(zip(GENRE_COLUMNS, axes.flatten())):
        cm = confusion_matrix(y_test[:, idx], y_pred[:, idx], labels=[0, 1])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Not " + genre, genre], yticklabels=["Not " + genre, genre],
        )
        ax.set_title(f"Confusion Matrix: {genre}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("Actual", fontsize=8)
    fig.suptitle(f"Confusion Matrices per Genre - {model_name}", fontsize=15, fontweight="bold", y=1.02)
    fig.savefig(out_dir / f"confusion_matrix_{slug}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # true-label x predicted-label co-occurrence counts
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        y_test.T @ y_pred, annot=True, fmt="d", cmap="Purples", cbar=True,
        xticklabels=GENRE_COLUMNS, yticklabels=GENRE_COLUMNS,
    )
    plt.suptitle(f"Multi-Label Confusion Matrix (True vs Predicted) - {model_name}", fontsize=13, fontweight="bold", y=1.02)
    plt.xlabel("Predicted Genre")
    plt.ylabel("True Genre")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.savefig(out_dir / f"multilabel_confusion_matrix_{slug}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_top_words(model, feature_names, model_name, out_dir, slug, top_n=5) -> None:
    fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(14, 18))
    for idx, (genre, ax) in enumerate(zip(GENRE_COLUMNS, axes.flatten())):
        est = model.estimators_[idx]
        if hasattr(est, "coef_"):
            weights = est.coef_[0]
        elif hasattr(est, "feature_importances_"):
            weights = est.feature_importances_
        else:
            weights = np.zeros(len(feature_names))
        top = weights.argsort()[-top_n:]
        ax.barh(feature_names[top], weights[top], color=sns.color_palette("crest", top_n))
        ax.set_title(f"Genre: {genre}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Weight / Importance", fontsize=9)
    fig.suptitle(f"Top Predictive Words per Genre - {model_name}", fontsize=15, fontweight="bold", y=1.02)
    fig.savefig(out_dir / f"top_features_{slug}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_reports_and_plots(fs) -> None:
    X_val, y_val = load_split(fs, "val")
    X_test, y_test = load_split(fs, "test")

    cm_dir = fs.reports_dir / "figures" / "confusion_matrix"
    fi_dir = fs.reports_dir / "figures" / "feature_importance"
    cm_dir.mkdir(parents=True, exist_ok=True)

    feature_names = None
    if fs.name == "tfidf":
        vectorizer = joblib.load(fs.models_dir / "tfidf_vectorizer.pkl")
        feature_names = np.asarray(vectorizer.get_feature_names_out())
        fi_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for slug, name in MODEL_NAMES.items():
        path = fs.models_dir / f"{slug}.pkl"
        if not path.exists():
            print(f"[{fs.name}] {name}: no trained model, skipping")
            continue

        print(f"[{fs.name}] reports for {name}...")
        model = joblib.load(path)
        threshold, _ = tune_threshold(y_val, get_scores(model, X_val))  # validation only
        y_pred = (get_scores(model, X_test) >= threshold).astype(int)

        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, y_pred, average=None, zero_division=0
        )
        for idx, genre in enumerate(GENRE_COLUMNS):
            rows.append(
                {
                    "Features": fs.name,
                    "Model": name,
                    "Threshold": threshold,
                    "Genre": genre,
                    "Precision": precision[idx],
                    "Recall": recall[idx],
                    "F1-Score": f1[idx],
                    "Support (True samples)": support[idx],
                }
            )

        plot_confusion_matrices(y_test, y_pred, name, cm_dir, slug)
        if feature_names is not None:
            plot_top_words(model, feature_names, name, fi_dir, slug)

    if not rows:
        print(f"No trained models found for '{fs.name}'.")
        return
    csv_path = fs.reports_dir / "per_genre_detailed_performance.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"[{fs.name}] per-genre metrics: {csv_path}\n[{fs.name}] figures: {fs.reports_dir / 'figures'}/")


def main() -> None:
    args = feature_arg_parser("Per-genre reports and plots").parse_args()
    for fs in resolve_feature_sets(args.features):
        export_reports_and_plots(fs)


if __name__ == "__main__":
    main()
