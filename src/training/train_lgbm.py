from pathlib import Path
import joblib
from lightgbm import LGBMClassifier
import pandas as pd
from sklearn.metrics import f1_score, hamming_loss
from sklearn.model_selection import ParameterSampler
from sklearn.multioutput import MultiOutputClassifier

# Wybierz tryb: "embeddings" lub "tfidf"
FEATURE_MODE = "embeddings"

if FEATURE_MODE == "embeddings":
  SPLITS_DIR = Path("data/ml_ready_embeddings")
  MODEL_DIR = Path("models_embeddings")
  TRAIN_X_PATH = SPLITS_DIR / "X_train_emb.pkl"
  VAL_X_PATH = SPLITS_DIR / "X_val_emb.pkl"
elif FEATURE_MODE == "tfidf":
  SPLITS_DIR = Path("data/ml_ready")
  MODEL_DIR = Path("models")
  TRAIN_X_PATH = SPLITS_DIR / "X_train_tfidf.pkl"
  VAL_X_PATH = SPLITS_DIR / "X_val_tfidf.pkl"
else:
  raise ValueError("Nieznany FEATURE_MODE. Użyj 'embeddings' lub 'tfidf'.")

N_TRIALS = 12
RANDOM_STATE = 42
SELECTION_METRIC = "f1_micro"  # "f1_micro" lub "f1_macro"


def build_model(params: dict) -> MultiOutputClassifier:
  subsample = params["subsample"]
  base_estimator = LGBMClassifier(
      n_estimators=params["n_estimators"],
      learning_rate=params["learning_rate"],
      num_leaves=params["num_leaves"],
      max_depth=params["max_depth"],
      min_child_samples=params["min_child_samples"],
      subsample=subsample,
      subsample_freq=1 if subsample < 1.0 else 0,
      colsample_bytree=params["colsample_bytree"],
      class_weight=params["class_weight"],
      random_state=RANDOM_STATE,
      n_jobs=-1,
      verbose=-1,
  )
  # n_jobs=1 na zewnątrz, aby uniknąć kolizji wątków z n_jobs=-1 wewnątrz LGBMClassifier
  return MultiOutputClassifier(base_estimator, n_jobs=1)


def main():
  X_train = joblib.load(TRAIN_X_PATH)
  X_val = joblib.load(VAL_X_PATH)
  y_train = pd.read_csv(SPLITS_DIR / "y_train.csv")
  y_val = pd.read_csv(SPLITS_DIR / "y_val.csv")

  param_distributions = {
      "n_estimators": [150, 250, 400],
      "learning_rate": [0.03, 0.05, 0.1],
      "num_leaves": [15, 31, 63],
      "max_depth": [-1, 8, 15, 25],
      "min_child_samples": [10, 20, 40],
      "subsample": [0.7, 0.85, 1.0],
      "colsample_bytree": [0.3, 0.5, 0.8, 1.0],
      "class_weight": [None, "balanced"],
  }

  trials = list(
      ParameterSampler(
          param_distributions, n_iter=N_TRIALS, random_state=RANDOM_STATE
      )
  )

  best_score = -1.0
  best_params = None
  best_model = None
  best_metrics = None
  trials_log = []

  print(
      f"Trening i tuning LightGBM [{FEATURE_MODE}] ({N_TRIALS} prób na"
      " walidacji)..."
  )

  for idx, params in enumerate(trials, start=1):
    model = build_model(params)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    f1_micro = f1_score(y_val, y_pred, average="micro")
    f1_macro = f1_score(y_val, y_pred, average="macro")
    h_loss = hamming_loss(y_val, y_pred)

    score = f1_micro if SELECTION_METRIC == "f1_micro" else f1_macro

    trials_log.append({
        "trial": idx,
        "f1_micro": f1_micro,
        "f1_macro": f1_macro,
        "hamming_loss": h_loss,
        **params,
    })

    print(
        f"  [{idx}/{N_TRIALS}] F1-Micro: {f1_micro:.4f} | "
        f"F1-Macro: {f1_macro:.4f} | Hamming: {h_loss:.4f} | "
        f"lr={params['learning_rate']}, leaves={params['num_leaves']}, "
        f"cw={params['class_weight']}"
    )

    if score > best_score:
      best_score = score
      best_params = params
      best_model = model
      best_metrics = {
          "Model": "LightGBM",
          "Feature_Mode": FEATURE_MODE,
          "F1-Micro": f1_micro,
          "F1-Macro": f1_macro,
          "Hamming Loss": h_loss,
          "Best_Params": str(params),
      }

  print(
      f"\n[LightGBM - Best Validation ({FEATURE_MODE})] "
      f"F1-Micro: {best_metrics['F1-Micro']:.4f} | "
      f"F1-Macro: {best_metrics['F1-Macro']:.4f} | "
      f"Hamming Loss: {best_metrics['Hamming Loss']:.4f}"
  )
  print("Najlepsze parametry:", best_params)

  MODEL_DIR.mkdir(parents=True, exist_ok=True)
  joblib.dump(best_model, MODEL_DIR / "lightgbm.pkl")
  pd.DataFrame([best_metrics]).to_csv(
      MODEL_DIR / "metrics_lightgbm.csv", index=False
  )
  pd.DataFrame(trials_log).to_csv(
      MODEL_DIR / "tuning_lightgbm_trials.csv", index=False
  )


if __name__ == "__main__":
  main()