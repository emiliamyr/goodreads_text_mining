import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_fscore_support

SPLITS_DIR = Path("data/ml_ready")
MODEL_DIR = Path("models")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures" / "feature_importance"

GENRE_COLUMNS = [
    'contemporary_literary', 'fantasy', 'historical', 'horror', 
    'informational', 'mystery_thriller', 'romance', 'science_fiction'
]

# Style configuration
sns.set_theme(style="whitegrid")
plt.rcParams.update({'figure.autolayout': True})

def export_reports_and_plots():
    print("Loading data, vectorizer, and models...")
    X_test = joblib.load(SPLITS_DIR / "X_test_tfidf.pkl")
    y_test = pd.read_csv(SPLITS_DIR / "y_test.csv").values
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
    feature_names = np.array(vectorizer.get_feature_names_out())

    model_files = [f for f in MODEL_DIR.glob("*.pkl") if f.name != "tfidf_vectorizer.pkl"]
    
    if not model_files:
        print("No trained models found in models/ folder!")
        return

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    all_per_genre_metrics = []

    for model_path in model_files:
        model_name = model_path.stem.replace("_", " ").title()
        model_slug = model_path.stem
        model = joblib.load(model_path)
        
        print(f"\nProcessing reports and feature plots for: {model_name}...")
        y_pred = model.predict(X_test)

        # 1. Per-genre metrics calculation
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
                "Support (True samples)": support[idx]
            })

        # 2. Generate and save Top Features Plot per model
        fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(14, 18))
        axes = axes.flatten()

        for idx, genre in enumerate(GENRE_COLUMNS):
            estimator = model.estimators_[idx]
            
            if hasattr(estimator, "coef_"):
                weights = estimator.coef_[0]
            elif hasattr(estimator, "feature_importances_"):
                weights = estimator.feature_importances_
            else:
                weights = np.zeros(len(feature_names))

            top_indices = weights.argsort()[-5:][::-1]
            top_words = feature_names[top_indices]
            top_weights = weights[top_indices]

            ax = axes[idx]
            sns.barplot(x=top_weights, y=top_words, ax=ax, palette="crest", orient='h')
            ax.set_title(f"Genre: {genre}", fontsize=11, fontweight='bold')
            ax.set_xlabel("Weight / Importance", fontsize=9)
            ax.set_ylabel("")

        plt.suptitle(f"Top Predictive Words per Genre - {model_name}", fontsize=15, fontweight='bold', y=1.02)
        
        plot_path = FIGURES_DIR / f"top_features_{model_slug}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f" -> Saved feature plot: {plot_path}")

    # 3. Save comprehensive per-genre CSV report
    per_genre_df = pd.DataFrame(all_per_genre_metrics)
    csv_path = REPORTS_DIR / "per_genre_detailed_performance.csv"
    per_genre_df.to_csv(csv_path, index=False)
    
    print("\n" + "="*70)
    print(" EXPORT COMPLETE ")
    print("="*70)
    print(f"Detailed per-genre metrics saved to: {csv_path}")
    print(f" Feature importance plots saved to:   {FIGURES_DIR}/")
    print("="*70)

if __name__ == "__main__":
    export_reports_and_plots()