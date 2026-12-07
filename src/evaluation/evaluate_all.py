"""Benchmark every trained model on the TEST split.

Run from anywhere:  python src/evaluation/evaluate_all.py [--features tfidf|embeddings|all]

Protocol
  1. The decision threshold is tuned on the VALIDATION split only.
  2. The "best" model is chosen by its VALIDATION score.
  3. The TEST split is used once, for reporting, and never for choosing anything.
"""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from goodreads_text_mining.ml.common import (
    BASE_DIR,
    FEATURE_SETS,
    MODEL_NAMES,
    compute_metrics,
    feature_arg_parser,
    get_scores,
    load_split,
    resolve_feature_sets,
    tune_threshold,
)

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.autolayout": True})
COMPARISON_DIR = BASE_DIR / "reports"


def evaluate_feature_set(fs) -> pd.DataFrame:
    X_val, y_val = load_split(fs, "val")
    X_test, y_test = load_split(fs, "test")

    rows = []
    for slug, name in MODEL_NAMES.items():
        path = fs.models_dir / f"{slug}.pkl"
        if not path.exists():
            print(f"[{fs.name}] {name}: no trained model at {path}, skipping")
            continue

        model = joblib.load(path)
        threshold, val_f1 = tune_threshold(y_val, get_scores(model, X_val))
        test_scores = get_scores(model, X_test)
        default = compute_metrics(y_test, (test_scores >= 0.5).astype(int))
        tuned = compute_metrics(y_test, (test_scores >= threshold).astype(int))

        print(
            f"[{fs.name}] {name}: thr={threshold:.2f} | Val F1-Micro={val_f1:.4f} | "
            f"Test F1-Micro default={default['F1-Micro']:.4f} tuned={tuned['F1-Micro']:.4f}"
        )
        rows.append(
            {
                "Features": fs.name,
                "Model": name,
                "Optimal Threshold": threshold,
                "Val F1-Micro (Tuned)": val_f1,
                "Test F1-Micro (Default)": default["F1-Micro"],
                "Test F1-Micro (Tuned)": tuned["F1-Micro"],
                "Test F1-Macro (Tuned)": tuned["F1-Macro"],
                "Test Hamming Loss": tuned["Hamming Loss"],
            }
        )

    return pd.DataFrame(rows)


def plot_feature_set(fs, results: pd.DataFrame) -> None:
    fig_dir = fs.reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(11, 6))
    ax = sns.barplot(
        data=results, x="Model", y="Test F1-Micro (Tuned)", hue="Model", palette="viridis", legend=False
    )
    ax.set_title(f"Test Micro-F1 ({fs.name}, threshold tuned on validation)", fontweight="bold")
    ax.set_ylim(0, 1.0)
    for bar in ax.patches:
        ax.annotate(
            f"{bar.get_height():.4f}",
            (bar.get_x() + bar.get_width() / 2.0, bar.get_height() - 0.05),
            ha="center", va="center", color="white", fontweight="bold",
        )
    plt.savefig(fig_dir / "models_f1_comparison_tuned.png", dpi=300)
    plt.close()


def plot_feature_comparison(results: pd.DataFrame) -> None:
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(11, 6))
    ax = sns.barplot(data=results, x="Model", y="Test F1-Micro (Tuned)", hue="Features")
    ax.set_title("TF-IDF vs embeddings: test Micro-F1 (threshold tuned on validation)", fontweight="bold")
    ax.set_ylim(0, 1.0)
    plt.savefig(COMPARISON_DIR / "feature_comparison.png", dpi=300)
    plt.close()


def main() -> None:
    args = feature_arg_parser("Benchmark trained models on the test split").parse_args()
    all_results = []

    for fs in resolve_feature_sets(args.features):
        results = evaluate_feature_set(fs)
        if results.empty:
            print(f"No trained models found for '{fs.name}'. Run the training scripts first.")
            continue

        # model selection uses VALIDATION only; test numbers are just reported
        results = results.sort_values("Val F1-Micro (Tuned)", ascending=False).reset_index(drop=True)
        fs.reports_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(fs.reports_dir / "benchmark.csv", index=False)
        plot_feature_set(fs, results)

        print("\n" + "=" * 90)
        print(f" BENCHMARK: {fs.name} (sorted by validation score)")
        print("=" * 90)
        print(results.to_string(index=False))
        best = results.iloc[0]
        print(
            f"\nSelected on validation: {best['Model']} "
            f"(test F1-Micro {best['Test F1-Micro (Tuned)']:.4f}, threshold {best['Optimal Threshold']:.2f})\n"
        )
        all_results.append(results)

    if len(all_results) > 1:
        combined = pd.concat(all_results, ignore_index=True)
        combined.to_csv(COMPARISON_DIR / "benchmark_all.csv", index=False)
        plot_feature_comparison(combined)
        print(f"Combined table and chart saved to {COMPARISON_DIR}/")


if __name__ == "__main__":
    main()
