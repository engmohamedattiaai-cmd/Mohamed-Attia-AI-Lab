
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path("data")
MODEL_DIR = Path("models")

FEATURE_COLUMNS = ["temperature", "power_value"]
TARGET_COLUMN = "label"


def main():
    train_path = DATA_DIR / "train_dataset.csv"
    val_path = DATA_DIR / "validation_dataset.csv"

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            "Training files not found. Run prepare_data.py first."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]

    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df[TARGET_COLUMN]

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                random_state=42,
                max_iter=1000,
            )),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)

        predictions = model.predict(X_val)
        score = f1_score(
            y_val,
            predictions,
            zero_division=0,
        )

        results.append({
            "name": name,
            "model": model,
            "validation_f1": score,
        })

        print(f"{name} validation F1-score: {score:.4f}")

    # Select the model with the best validation F1-score
    best_result = max(
        results,
        key=lambda result: result["validation_f1"],
    )

    model_path = MODEL_DIR / "model.joblib"
    joblib.dump(best_result["model"], model_path)

    print("\nTraining completed!")
    print(f"Selected model: {best_result['name']}")
    print(f"Validation F1-score: {best_result['validation_f1']:.4f}")
    print(f"Saved model to: {model_path.resolve()}")


if __name__ == "__main__":
    main()
