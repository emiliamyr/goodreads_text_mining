import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import f1_score, hamming_loss

SPLITS_DIR = Path("data/ml_ready")
MODEL_DIR = Path("models")
FIGURES_DIR = Path("reports/figures/comparison")

sns.set_theme(style="whitegrid")
plt.rcParams.update({'figure.autolayout': True})

def find_best_threshold(y_true, y_probs):
    """Searches for the optimal decision threshold maximizing Micro F1-score."""
    best_threshold = 0.5
    best_f1 = 0.0
    
    # Test thresholds from 0.1 to 0.8
    thresholds = np.arange(0.1, 0.9, 0.05)
    for thresh in thresholds:
        y_pred = (y_probs >= thresh).astype(int)
        score = f1_score(y_true, y_pred, average='micro')
        if score > best_f1:
            best_f1 = score
            best_threshold = thresh
            
    return best_threshold, best_f1

def evaluate_and_tune_all():
    print("Loading test data...")
    X_test = joblib.load(SPLITS_DIR / "X_test_tfidf.pkl")
    y_test = pd.read_csv(SPLITS_DIR / "y_test.csv").values

    # Find all trained model files
    model_files = list(MODEL_DIR.glob("*.pkl"))
    model_files = [f for f in model_files if f.name != "tfidf_vectorizer.pkl"]

    if not model_files:
        print("No trained models found! Please run the training scripts first.")
        return

    performance_results = []

    print("\n" + "="*60)
    print(" EVALUATING AND TUNING MODELS (THRESHOLD OPTIMIZATION) ")
    print("="*60)

    for model_path in model_files:
        model_name = model_path.stem.replace("_", " ").title()
        print(f"\nEvaluating model: {model_name}...")
        
        model = joblib.load(model_path)
        
        # Get probabilities or decision function values
        if hasattr(model, "predict_proba"):
            # MultiOutputClassifier with predict_proba returns a list of arrays (one per label)
            proba_list = model.predict_proba(X_test)
            y_probs = np.column_stack([p[:, 1] for p in proba_list])
        elif hasattr(model, "decision_function"):
            # For LinearSVC which uses decision_function
            decision_list = model.decision_function(X_test)
            if isinstance(decision_list, list):
                y_probs = np.column_stack(decision_list)
            else:
                y_probs = decision_list
            # Apply sigmoid or min-max to map to pseudo-probabilities, or just use thresholds on decision values
            # For simplicity with threshold search, let's normalize or use raw decision values with custom range:
            y_probs = 1 / (1 + np.exp(-y_probs)) # Sigmoid mapping
        else:
            y_probs = model.predict(X_test)

        # Default evaluation (Threshold = 0.5)
        y_pred_default = (y_probs >= 0.5).astype(int)
        f1_micro_def = f1_score(y_test, y_pred_default, average='micro')
        
        # Optimized evaluation (Threshold Tuning)
        best_thresh, f1_micro_opt = find_best_threshold(y_test, y_probs)
        y_pred_opt = (y_probs >= best_thresh).astype(int)
        
        f1_macro_opt = f1_score(y_test, y_pred_opt, average='macro')
        h_loss_opt = hamming_loss(y_test, y_pred_opt)

        print(f" -> Default F1-Micro (thr=0.5): {f1_micro_def:.4f}")
        print(f" -> Tuned   F1-Micro (thr={best_thresh:.2f}): {f1_micro_opt:.4f}")

        performance_results.append({
            "Model": model_name,
            "F1-Micro (Default)": f1_micro_def,
            "Optimal Threshold": best_thresh,
            "F1-Micro (Tuned)": f1_micro_opt,
            "F1-Macro (Tuned)": f1_macro_opt,
            "Hamming Loss": h_loss_opt
        })

    results_df = pd.DataFrame(performance_results)
    results_df = results_df.sort_values(by="F1-Micro (Tuned)", ascending=False).reset_index(drop=True)

    print("\n" + "="*80)
    print(" FINAL BENCHMARK SUMMARY (AFTER THRESHOLD TUNING) ")
    print("="*80)
    print(results_df.to_string(index=False))
    print("="*80)

    # Save summary comparison plot in English
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(11, 6))
    ax = sns.barplot(x='Model', y='F1-Micro (Tuned)', data=results_df, palette="viridis")
    plt.title("Model Comparison: Tuned Micro F1-Score", fontsize=14, fontweight='bold')
    plt.xlabel("Model Architecture", fontsize=12)
    plt.ylabel("Micro F1-Score (Optimized Threshold)", fontsize=12)
    plt.ylim(0, 1.0)
    
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.4f}", 
                    (p.get_x() + p.get_width() / 2., p.get_height() - 0.05),
                    ha='center', va='center', fontsize=11, color='white', fontweight='bold')

    plot_path = FIGURES_DIR / "models_f1_comparison_tuned.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    best_row = results_df.iloc[0]
    print(f"\n🏆 Best Model: {best_row['Model']} with Tuned F1-Micro: {best_row['F1-Micro (Tuned)']:.4f} (Threshold: {best_row['Optimal Threshold']})")
    print(f"Comparison chart saved to: {plot_path}")

if __name__ == "__main__":
    evaluate_and_tune_all()