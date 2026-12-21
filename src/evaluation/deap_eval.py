from pathlib import Path
import re
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

# Wybierz tryb: "embeddings" lub "tfidf"
FEATURE_MODE = "tfidf"
DEFAULT_THRESHOLD = 0.5

if FEATURE_MODE == "embeddings":
  SPLITS_DIR = Path("data/ml_ready_embeddings")
  MODEL_DIR = Path("models_embeddings")
  REPORTS_DIR = Path("reports/embeddings")
  BENCHMARK_CSV = Path(
      "reports/figures/comparison_embeddings/benchmark_test_embeddings.csv"
  )
  TEST_X_NAME = "X_test_emb.pkl"
elif FEATURE_MODE == "tfidf":
  SPLITS_DIR = Path("data/ml_ready")
  MODEL_DIR = Path("models")
  REPORTS_DIR = Path("reports/tfidf")
  BENCHMARK_CSV = Path(
      "reports/figures/comparison_tfidf/benchmark_test_tfidf.csv"
  )
  TEST_X_NAME = "X_test_tfidf.pkl"
else:
  raise ValueError("Nieznany FEATURE_MODE. Użyj 'embeddings' lub 'tfidf'.")

CM_FIGURES_DIR = REPORTS_DIR / "figures" / "confusion_matrix"
FI_FIGURES_DIR = REPORTS_DIR / "figures" / "feature_importance"

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.autolayout": True})


def normalize_model_key(name: str) -> str:
  return re.sub(r"[_\s\-]+", " ", str(name).strip().lower())


def load_thresholds_map(csv_path: Path) -> dict:
  if not csv_path.exists():
    print(f"[WARN] Plik progów nie istnieje: {csv_path}")
    return {}

  df = pd.read_csv(csv_path)
  if not {"Model", "Optimal Threshold"}.issubset(df.columns):
    print(
        f"[WARN] Brak wymaganych kolumn w {csv_path}. Dostępne:"
        f" {list(df.columns)}"
    )
    return {}

  thresholds = pd.to_numeric(df["Optimal Threshold"], errors="coerce")
  mapping = {}
  for model_col, thr_val in zip(df["Model"], thresholds):
    if pd.notna(thr_val):
      mapping[normalize_model_key(model_col)] = float(thr_val)

  print(f"[INFO] Wczytano progi z {csv_path}:")
  for k, v in mapping.items():
    print(f"   - {k}: {v:.4f}")
  return mapping


def get_scores_or_probs(model, X):
  if hasattr(model, "predict_proba"):
    proba_list = model.predict_proba(X)
    cols = []
    for p in proba_list:
      p_arr = np.asarray(p)
      if p_arr.ndim == 2 and p_arr.shape[1] > 1:
        cols.append(p_arr[:, 1])
      else:
        cols.append(p_arr.ravel())
    return np.column_stack(cols)

  if hasattr(model, "decision_function"):
    raw = model.decision_function(X)
    scores = np.column_stack(raw) if isinstance(raw, list) else np.asarray(raw)
    clipped = np.clip(scores, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))

  if hasattr(model, "estimators_"):
    cols = []
    has_any_score = False
    for est in model.estimators_:
      if hasattr(est, "predict_proba"):
        p = np.asarray(est.predict_proba(X))
        cols.append(p[:, 1] if p.ndim == 2 and p.shape[1] > 1 else p.ravel())
        has_any_score = True
      elif hasattr(est, "decision_function"):
        s = np.asarray(est.decision_function(X)).ravel()
        clipped = np.clip(s, -50.0, 50.0)
        cols.append(1.0 / (1.0 + np.exp(-clipped)))
        has_any_score = True
    if has_any_score:
      return np.column_stack(cols)

  return None


def plot_top_tfidf_features(
    model, feature_names, genre_columns, model_name, model_slug
):
  if feature_names is None or not hasattr(model, "estimators_"):
    return

  FI_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
  fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(14, 18))
  axes = axes.flatten()

  has_any_weights = False
  for idx, genre in enumerate(genre_columns):
    estimator = model.estimators_[idx]
    if hasattr(estimator, "coef_"):
      weights = np.asarray(estimator.coef_).ravel()
      has_any_weights = True
    elif hasattr(estimator, "feature_importances_"):
      weights = np.asarray(estimator.feature_importances_).ravel()
      has_any_weights = True
    else:
      weights = np.zeros(len(feature_names))

    top_indices = weights.argsort()[-5:][::-1]
    top_words = feature_names[top_indices]
    top_weights = weights[top_indices]

    ax = axes[idx]
    sns.barplot(
        x=top_weights,
        y=top_words,
        hue=top_words,
        ax=ax,
        palette="crest",
        orient="h",
        legend=False,
    )
    ax.set_title(f"Genre: {genre}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Weight / Importance", fontsize=9)
    ax.set_ylabel("")

  if not has_any_weights:
    plt.close(fig)
    return

  plt.suptitle(
      f"Top Predictive Words per Genre - {model_name}",
      fontsize=15,
      fontweight="bold",
      y=1.02,
  )
  plot_path = FI_FIGURES_DIR / f"top_features_{model_slug}.png"
  plt.savefig(plot_path, dpi=300, bbox_inches="tight")
  plt.close()
  print(f" -> Saved feature plot: {plot_path}")


def export_reports_and_plots():
  print(f"Loading test data and models [{FEATURE_MODE}]...")
  X_test = joblib.load(SPLITS_DIR / TEST_X_NAME)
  y_test_df = pd.read_csv(SPLITS_DIR / "y_test.csv")
  genre_columns = list(y_test_df.columns)
  y_test = y_test_df.values

  thresholds_map = load_thresholds_map(BENCHMARK_CSV)

  vectorizer_path = MODEL_DIR / "tfidf_vectorizer.pkl"
  feature_names = None
  if FEATURE_MODE == "tfidf" and vectorizer_path.exists():
    vectorizer = joblib.load(vectorizer_path)
    feature_names = np.array(vectorizer.get_feature_names_out())

  model_files = sorted(
      f
      for f in MODEL_DIR.glob("*.pkl")
      if not f.name.startswith("X_") and f.name != "tfidf_vectorizer.pkl"
  )
  if not model_files:
    print(f"No trained models found in {MODEL_DIR}!")
    return

  REPORTS_DIR.mkdir(parents=True, exist_ok=True)
  CM_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

  all_per_genre_metrics = []

  for model_path in model_files:
    model_name = model_path.stem.replace("_", " ").title()
    model_slug = model_path.stem
    model = joblib.load(model_path)

    key = normalize_model_key(model_path.stem)
    scores = get_scores_or_probs(model, X_test)

    if scores is not None:
      if key in thresholds_map:
        thr = thresholds_map[key]
        thr_source = "CSV"
      else:
        thr = DEFAULT_THRESHOLD
        thr_source = "FALLBACK"
      y_pred = (scores >= thr).astype(int)
    else:
      y_pred = model.predict(X_test)
      thr = 0.5
      thr_source = "MODEL.PREDICT (0.50)"

    print(
        f"\nProcessing {model_name} | threshold={thr:.2f} [{thr_source}]..."
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, average=None, zero_division=0
    )

    for idx, genre in enumerate(genre_columns):
      all_per_genre_metrics.append({
          "Model": model_name,
          "Threshold_Used": thr,
          "Threshold_Source": thr_source,
          "Genre": genre,
          "Precision": precision[idx],
          "Recall": recall[idx],
          "F1-Score": f1[idx],
          "Support (True samples)": int(support[idx]),
      })

    if FEATURE_MODE == "tfidf" and feature_names is not None:
      plot_top_tfidf_features(
          model, feature_names, genre_columns, model_name, model_slug
      )

    # 1. Binary Confusion Matrices per genre (4x2 grid)
    fig_cm, axes_cm = plt.subplots(nrows=4, ncols=2, figsize=(12, 16))
    axes_cm = axes_cm.flatten()

    for idx, genre in enumerate(genre_columns):
      cm = confusion_matrix(y_test[:, idx], y_pred[:, idx])
      ax = axes_cm[idx]
      sns.heatmap(
          cm,
          annot=True,
          fmt="d",
          cmap="Blues",
          cbar=False,
          ax=ax,
          xticklabels=["Not " + genre, genre],
          yticklabels=["Not " + genre, genre],
      )
      ax.set_title(f"Confusion Matrix: {genre}", fontsize=10, fontweight="bold")
      ax.set_xlabel("Predicted", fontsize=8)
      ax.set_ylabel("Actual", fontsize=8)

    plt.suptitle(
        f"Confusion Matrices per Genre - {model_name} (thr={thr:.2f})",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    cm_path = CM_FIGURES_DIR / f"confusion_matrix_{model_slug}.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Diagnostyka y_pred przed macierzą współwystąpień
    print(
        f"   [DEBUG {model_name}] y_pred shape={y_pred.shape}, "
        f"mean={y_pred.mean():.4f}, col_sums={y_pred.sum(axis=0).tolist()}"
    )

    # 2. Multi-Label Co-occurrence Matrix (8x8)
    cm_multilabel = y_test.T @ y_pred
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_multilabel,
        annot=True,
        fmt="d",
        cmap="Purples",
        cbar=True,
        xticklabels=genre_columns,
        yticklabels=genre_columns,
    )
    plt.suptitle(
        f"Multi-Label Co-occurrence (True vs Predicted) - {model_name}"
        f" (thr={thr:.2f})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.xlabel("Predicted Genre", fontsize=11)
    plt.ylabel("True Genre", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    cm_nn_path = CM_FIGURES_DIR / f"multilabel_confusion_matrix_{model_slug}.png"
    plt.savefig(cm_nn_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f" -> Saved binary confusion matrix plot: {cm_path}")
    print(f" -> Saved N x N multilabel co-occurrence matrix: {cm_nn_path}")

  per_genre_df = pd.DataFrame(all_per_genre_metrics)
  csv_path = REPORTS_DIR / "per_genre_detailed_performance.csv"
  per_genre_df.to_csv(csv_path, index=False)

  print("\n" + "=" * 70)
  print(" EXPORT COMPLETE ")
  print("=" * 70)
  print(f"Detailed per-genre metrics saved to: {csv_path}")
  print(f"Confusion matrices saved to:         {CM_FIGURES_DIR}/")
  print("=" * 70)


if __name__ == "__main__":
  export_reports_and_plots()