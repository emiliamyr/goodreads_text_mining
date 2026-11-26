import joblib
import pandas as pd
from pathlib import Path
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, hamming_loss

SPLITS_DIR = Path("data/ml_ready_embeddings")
MODEL_DIR = Path("models_embeddings")

def main():
    X_train = joblib.load(SPLITS_DIR / "X_train_emb.pkl")

    X_val = joblib.load(SPLITS_DIR / "X_val_emb.pkl")
    y_train = pd.read_csv(SPLITS_DIR / "y_train.csv")
    y_val = pd.read_csv(SPLITS_DIR / "y_val.csv")

    print("Trening: Random Forest...")
    model = MultiOutputClassifier(RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1, max_depth=50))
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    f1_micro = f1_score(y_val, y_pred, average='micro')
    f1_macro = f1_score(y_val, y_pred, average='macro')
    h_loss = hamming_loss(y_val, y_pred)

    print(f"[Random Forest - Validation] F1-Micro: {f1_micro:.4f} | F1-Macro: {f1_macro:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "random_forest.pkl")
    
    metrics_df = pd.DataFrame([{"Model": "Random Forest", "F1-Micro": f1_micro, "F1-Macro": f1_macro, "Hamming Loss": h_loss}])
    metrics_df.to_csv(MODEL_DIR / "metrics_random_forest.csv", index=False)

if __name__ == "__main__":
    main()