import joblib
import pandas as pd
from pathlib import Path
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, hamming_loss

SPLITS_DIR = Path("data/ml_ready_embeddings")
MODEL_DIR = Path("models_embeddings")

def main():
    X_train = joblib.load(SPLITS_DIR / "X_train_emb.pkl")
    X_val = joblib.load(SPLITS_DIR / "X_val_emb.pkl")
    y_train = pd.read_csv(SPLITS_DIR / "y_train.csv")
    y_val = pd.read_csv(SPLITS_DIR / "y_val.csv")

    print("Training: Logistic Regression...")

    model = MultiOutputClassifier(LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', random_state=42))
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    f1_micro = f1_score(y_val, y_pred, average='micro')
    f1_macro = f1_score(y_val, y_pred, average='macro')
    h_loss = hamming_loss(y_val, y_pred)

    print(f"[Logistic Regression - Validation] F1-Micro: {f1_micro:.4f} | F1-Macro: {f1_macro:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(model, MODEL_DIR / "logistic_regression.pkl")
    
    metrics_df = pd.DataFrame([{
        "Model": "Logistic Regression", 
        "F1-Micro": f1_micro, 
        "F1-Macro": f1_macro, 
        "Hamming Loss": h_loss
    }])
    metrics_df.to_csv(MODEL_DIR / "metrics_logistic_regression.csv", index=False)
    print("Saved metrics to models/metrics_logistic_regression.csv")

if __name__ == "__main__":
    main()