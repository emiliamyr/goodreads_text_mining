# import joblib
# import pandas as pd
# import numpy as np
# from pathlib import Path
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

# SPLITS_DIR = Path("data/ml_ready")
# MODEL_DIR = Path("models")
# REPORTS_DIR = Path("reports")
# FIGURES_DIR = REPORTS_DIR / "figures" / "feature_importance"
# CM_FIGURES_DIR = REPORTS_DIR / "figures" / "confusion_matrix"

# GENRE_COLUMNS = [
#     'contemporary_literary', 'fantasy', 'historical', 'horror', 
#     'informational', 'mystery_thriller', 'romance', 'science_fiction'
# ]

# sns.set_theme(style="whitegrid")
# plt.rcParams.update({'figure.autolayout': True})

# def export_reports_and_plots():
#     print("Loading test data, vectorizer, and models...")
#     X_test = joblib.load(SPLITS_DIR / "X_test_tfidf.pkl")
#     y_test = pd.read_csv(SPLITS_DIR / "y_test.csv").values
#     vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
#     feature_names = np.array(vectorizer.get_feature_names_out())

#     model_files = [f for f in MODEL_DIR.glob("*.pkl") if f.name != "tfidf_vectorizer.pkl"]
    
#     if not model_files:
#         print("No trained models found in models/ folder!")
#         return

#     REPORTS_DIR.mkdir(parents=True, exist_ok=True)
#     FIGURES_DIR.mkdir(parents=True, exist_ok=True)
#     CM_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

#     all_per_genre_metrics = []

#     for model_path in model_files:
#         model_name = model_path.stem.replace("_", " ").title()
#         model_slug = model_path.stem
#         model = joblib.load(model_path)
        
#         print(f"\nProcessing reports, feature plots, and confusion matrices for: {model_name}...")
#         y_pred = model.predict(X_test)

#         precision, recall, f1, support = precision_recall_fscore_support(
#             y_test, y_pred, average=None, zero_division=0
#         )

#         for idx, genre in enumerate(GENRE_COLUMNS):
#             all_per_genre_metrics.append({
#                 "Model": model_name,
#                 "Genre": genre,
#                 "Precision": precision[idx],
#                 "Recall": recall[idx],
#                 "F1-Score": f1[idx],
#                 "Support (True samples)": support[idx]
#             })

#         # 2. Generate and save Top Features Plot per model
#         fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(14, 18))
#         axes = axes.flatten()

#         for idx, genre in enumerate(GENRE_COLUMNS):
#             estimator = model.estimators_[idx]
            
#             if hasattr(estimator, "coef_"):
#                 weights = estimator.coef_[0]
#             elif hasattr(estimator, "feature_importances_"):
#                 weights = estimator.feature_importances_
#             else:
#                 weights = np.zeros(len(feature_names))

#             top_indices = weights.argsort()[-5:][::-1]
#             top_words = feature_names[top_indices]
#             top_weights = weights[top_indices]

#             ax = axes[idx]
#             sns.barplot(x=top_weights, y=top_words, ax=ax, palette="crest", orient='h')
#             ax.set_title(f"Genre: {genre}", fontsize=11, fontweight='bold')
#             ax.set_xlabel("Weight / Importance", fontsize=9)
#             ax.set_ylabel("")

#         plt.suptitle(f"Top Predictive Words per Genre - {model_name}", fontsize=15, fontweight='bold', y=1.02)
        
#         plot_path = FIGURES_DIR / f"top_features_{model_slug}.png"
#         plt.savefig(plot_path, dpi=300, bbox_inches='tight')
#         plt.close()

#         # 3. Generate and save Binary Confusion Matrices per genre (4x2 grid)
#         fig_cm, axes_cm = plt.subplots(nrows=4, ncols=2, figsize=(12, 16))
#         axes_cm = axes_cm.flatten()

#         for idx, genre in enumerate(GENRE_COLUMNS):
#             cm = confusion_matrix(y_test[:, idx], y_pred[:, idx])
            
#             ax = axes_cm[idx]
#             sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
#                         xticklabels=['Not ' + genre, genre],
#                         yticklabels=['Not ' + genre, genre])
#             ax.set_title(f"Confusion Matrix: {genre}", fontsize=10, fontweight='bold')
#             ax.set_xlabel("Predicted", fontsize=8)
#             ax.set_ylabel("Actual", fontsize=8)

#         plt.suptitle(f"Confusion Matrices per Genre - {model_name}", fontsize=15, fontweight='bold', y=1.02)
        
#         cm_path = CM_FIGURES_DIR / f"confusion_matrix_{model_slug}.png"
#         plt.savefig(cm_path, dpi=300, bbox_inches='tight')
#         plt.close()

#         # 4. Multi-Label Confusion / Co-occurrence Matrix (8x8)

#         cm_multilabel = y_test.T @ y_pred  

#         plt.figure(figsize=(10, 8))
#         sns.heatmap(cm_multilabel, annot=True, fmt='d', cmap='Purples', cbar=True,
#                     xticklabels=GENRE_COLUMNS,
#                     yticklabels=GENRE_COLUMNS)

#         plt.suptitle(f"Multi-Label Confusion Matrix (True vs Predicted) - {model_name}", fontsize=13, fontweight='bold', y=1.02)
#         plt.xlabel("Predicted Genre", fontsize=11)
#         plt.ylabel("True Genre", fontsize=11)
#         plt.xticks(rotation=45, ha='right')
#         plt.yticks(rotation=0)

#         cm_nn_path = CM_FIGURES_DIR / f"multilabel_confusion_matrix_{model_slug}.png"
#         plt.savefig(cm_nn_path, dpi=300, bbox_inches='tight')
#         plt.close()
        
#         print(f" -> Saved feature plot: {plot_path}")
#         print(f" -> Saved binary confusion matrix plot: {cm_path}")
#         print(f" -> Saved N x N multilabel confusion matrix: {cm_nn_path}")

#     per_genre_df = pd.DataFrame(all_per_genre_metrics)
#     csv_path = REPORTS_DIR / "per_genre_detailed_performance.csv"
#     per_genre_df.to_csv(csv_path, index=False)
    
#     print("\n" + "="*70)
#     print(" EXPORT COMPLETE ")
#     print("="*70)
#     print(f"Detailed per-genre metrics saved to: {csv_path}")
#     print(f" Feature importance plots saved to:   {FIGURES_DIR}/")
#     print(f" Confusion matrices saved to:         {CM_FIGURES_DIR}/")
#     print("="*70)

# if __name__ == "__main__":
#     export_reports_and_plots()

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

SPLITS_DIR = Path("data/ml_ready_embeddings")
MODEL_DIR = Path("models_embeddings")
REPORTS_DIR = Path("reports/embeddings")
CM_FIGURES_DIR = REPORTS_DIR / "figures" / "confusion_matrix"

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

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.autolayout": True})


def export_reports_and_plots():
  print("Loading test data and embedding models...")
  X_test = joblib.load(SPLITS_DIR / "X_test_emb.pkl")
  y_test = pd.read_csv(SPLITS_DIR / "y_test.csv").values

  model_files = list(MODEL_DIR.glob("*.pkl"))
  if not model_files:
    print("No trained models found in models/embeddings/ folder!")
    return

  REPORTS_DIR.mkdir(parents=True, exist_ok=True)
  CM_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

  all_per_genre_metrics = []

  for model_path in model_files:
    model_name = model_path.stem.replace("_", " ").title()
    model_slug = model_path.stem
    model = joblib.load(model_path)

    print(f"\nProcessing reports and confusion matrices for: {model_name}...")
    y_pred = model.predict(X_test)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, average=None, zero_division=0
    )

    for idx, genre in enumerate(GENRE_COLUMNS):
      all_per_genre_metrics.append({
          "Model": model_name,
          "Genre": genre,
          "Precision": precision[idx],
          "Recall": recall[idx],
          "F1-Score": f1[idx],
          "Support (True samples)": support[idx],
      })

    # 1. Binary Confusion Matrices per genre (4x2 grid)
    fig_cm, axes_cm = plt.subplots(nrows=4, ncols=2, figsize=(12, 16))
    axes_cm = axes_cm.flatten()

    for idx, genre in enumerate(GENRE_COLUMNS):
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
        f"Confusion Matrices per Genre - {model_name}",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    cm_path = CM_FIGURES_DIR / f"confusion_matrix_{model_slug}.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Multi-Label Co-occurrence Matrix (8x8)
    cm_multilabel = y_test.T @ y_pred
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_multilabel,
        annot=True,
        fmt="d",
        cmap="Purples",
        cbar=True,
        xticklabels=GENRE_COLUMNS,
        yticklabels=GENRE_COLUMNS,
    )
    plt.suptitle(
        f"Multi-Label Confusion Matrix (True vs Predicted) - {model_name}",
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
    print(f" -> Saved N x N multilabel confusion matrix: {cm_nn_path}")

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