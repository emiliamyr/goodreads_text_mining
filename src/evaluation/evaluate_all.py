import warnings
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import f1_score, hamming_loss, precision_score, recall_score

# Wybierz tryb: "embeddings" lub "tfidf"
FEATURE_MODE = "tfidf"

if FEATURE_MODE == "embeddings":
  SPLITS_DIR = Path("data/ml_ready_embeddings")
  MODEL_DIR = Path("models_embeddings")
  FIGURES_DIR = Path("reports/figures/comparison_embeddings")
  TRAIN_X_NAME = "X_train_emb.pkl"
  VAL_X_NAME = "X_val_emb.pkl"
  TEST_X_NAME = "X_test_emb.pkl"
elif FEATURE_MODE == "tfidf":
  SPLITS_DIR = Path("data/ml_ready")
  MODEL_DIR = Path("models")
  FIGURES_DIR = Path("reports/figures/comparison_tfidf")
  TRAIN_X_NAME = "X_train_tfidf.pkl"
  VAL_X_NAME = "X_val_tfidf.pkl"
  TEST_X_NAME = "X_test_tfidf.pkl"
else:
  raise ValueError("Nieznany FEATURE_MODE. Użyj 'embeddings' lub 'tfidf'.")

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.autolayout": True})


def find_best_threshold(y_true, y_probs):
  best_threshold = 0.5
  best_f1 = -1.0

  thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
  for thresh in thresholds:
    y_pred = (y_probs >= thresh).astype(int)
    score = f1_score(y_true, y_pred, average="micro", zero_division=0)
    if score > best_f1:
      best_f1 = score
      best_threshold = float(thresh)

  return best_threshold, best_f1


def get_probabilities(model, X):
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

  return model.predict(X).astype(float)


def save_per_genre_report(
    y_true, y_pred, genre_names, model_name, out_csv_path
):
  rows = []
  for idx, genre in enumerate(genre_names):
    yt = y_true[:, idx]
    yp = y_pred[:, idx]
    rows.append({
        "Model": model_name,
        "Genre": genre,
        "Support_Test": int(yt.sum()),
        "Pred_Positives": int(yp.sum()),
        "Precision": precision_score(yt, yp, zero_division=0),
        "Recall": recall_score(yt, yp, zero_division=0),
        "F1": f1_score(yt, yp, zero_division=0),
    })
  pd.DataFrame(rows).to_csv(out_csv_path, index=False)


def evaluate_and_tune_all():
  warnings.filterwarnings("ignore", category=RuntimeWarning)

  print(f"Loading validation and test data [{FEATURE_MODE}]...")
  y_val_df = pd.read_csv(SPLITS_DIR / "y_val.csv")
  y_test_df = pd.read_csv(SPLITS_DIR / "y_test.csv")
  genre_names = list(y_test_df.columns)

  X_val = joblib.load(SPLITS_DIR / VAL_X_NAME)
  y_val = y_val_df.values

  X_test = joblib.load(SPLITS_DIR / TEST_X_NAME)
  y_test = y_test_df.values

  model_files = sorted(
      f
      for f in MODEL_DIR.glob("*.pkl")
      if f.name != "tfidf_vectorizer.pkl" and not f.name.startswith("X_")
  )

  if not model_files:
    print(f"No trained models found in {MODEL_DIR}!")
    return

  FIGURES_DIR.mkdir(parents=True, exist_ok=True)
  performance_results = []

  print("\n" + "=" * 68)
  print(" TUNING THRESHOLDS ON VALIDATION & EVALUATING ON TEST SPLIT ")
  print("=" * 68)

  for model_path in model_files:
    model_name = model_path.stem.replace("_", " ").title()
    print(f"\nEvaluating model: {model_name}...")

    model = joblib.load(model_path)

    y_val_probs = get_probabilities(model, X_val)
    best_thresh, val_f1_micro = find_best_threshold(y_val, y_val_probs)

    y_test_probs = get_probabilities(model, X_test)

    y_pred_default = (y_test_probs >= 0.5).astype(int)
    f1_micro_def = f1_score(
        y_test, y_pred_default, average="micro", zero_division=0
    )
    f1_macro_def = f1_score(
        y_test, y_pred_default, average="macro", zero_division=0
    )
    h_loss_def = hamming_loss(y_test, y_pred_default)

    y_pred_opt = (y_test_probs >= best_thresh).astype(int)
    f1_micro_opt = f1_score(y_test, y_pred_opt, average="micro", zero_division=0)
    f1_macro_opt = f1_score(y_test, y_pred_opt, average="macro", zero_division=0)
    h_loss_opt = hamming_loss(y_test, y_pred_opt)

    safe_slug = model_path.stem
    save_per_genre_report(
        y_test,
        y_pred_opt,
        genre_names,
        model_name,
        FIGURES_DIR / f"per_genre_{safe_slug}.csv",
    )

    print(
        f" -> Val Best Thr: {best_thresh:.2f} (Val F1-Micro: {val_f1_micro:.4f})"
    )
    print(
        f" -> Test (thr=0.50): F1-Micro={f1_micro_def:.4f} |"
        f" F1-Macro={f1_macro_def:.4f} | Hamming={h_loss_def:.4f}"
    )
    print(
        f" -> Test (thr={best_thresh:.2f}): F1-Micro={f1_micro_opt:.4f} |"
        f" F1-Macro={f1_macro_opt:.4f} | Hamming={h_loss_opt:.4f}"
    )

    performance_results.append({
        "Model": model_name,
        "Optimal Threshold": best_thresh,
        "F1-Micro (Default 0.5)": f1_micro_def,
        "F1-Micro (Tuned)": f1_micro_opt,
        "F1-Macro (Default 0.5)": f1_macro_def,
        "F1-Macro (Tuned)": f1_macro_opt,
        "Hamming Loss (Default 0.5)": h_loss_def,
        "Hamming Loss (Tuned)": h_loss_opt,
    })

  results_df = (
      pd.DataFrame(performance_results)
      .sort_values(by="F1-Micro (Tuned)", ascending=False)
      .reset_index(drop=True)
  )

  csv_out = FIGURES_DIR / f"benchmark_test_{FEATURE_MODE}.csv"
  results_df.to_csv(csv_out, index=False)

  print("\n" + "=" * 95)
  print(" FINAL BENCHMARK SUMMARY (TEST SPLIT AFTER VALIDATION TUNING) ")
  print("=" * 95)
  print(results_df.to_string(index=False))
  print("=" * 95)

  plt.figure(figsize=(11, 6))
  ax = sns.barplot(
      x="Model",
      y="F1-Micro (Tuned)",
      hue="Model",
      data=results_df,
      palette="viridis",
      legend=False,
  )
  plt.title(
      f"Model Comparison: Tuned Micro F1-Score [{FEATURE_MODE}] (Test Split)",
      fontsize=14,
      fontweight="bold",
  )
  plt.xlabel("Model Architecture", fontsize=12)
  plt.ylabel("Micro F1-Score (Optimized Threshold)", fontsize=12)
  plt.ylim(0, 1.0)

  for p in ax.patches:
    h = p.get_height()
    if h > 0:
      ax.annotate(
          f"{h:.4f}",
          (p.get_x() + p.get_width() / 2.0, max(h - 0.05, 0.03)),
          ha="center",
          va="center",
          fontsize=11,
          color="white",
          fontweight="bold",
      )

  plot_path = FIGURES_DIR / "models_f1_comparison_tuned.png"
  plt.savefig(plot_path, dpi=300)
  plt.close()

  best_row = results_df.iloc[0]
  print(
      f"\nBest Model: {best_row['Model']} | Tuned F1-Micro:"
      f" {best_row['F1-Micro (Tuned)']:.4f} | Thr:"
      f" {best_row['Optimal Threshold']:.2f}"
  )
  print(f"Saved summary CSV: {csv_out}")
  print(f"Saved comparison chart: {plot_path}")


if __name__ == "__main__":
  evaluate_and_tune_all()