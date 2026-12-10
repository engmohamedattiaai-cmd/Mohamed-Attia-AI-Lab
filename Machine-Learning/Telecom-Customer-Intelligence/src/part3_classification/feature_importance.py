
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = BASE_DIR / "outputs" / "part3_classification"
MODEL_DIR = BASE_DIR / "models"

IMPORTANCE_DIR = OUTPUT_DIR / "feature_importance"
IMPORTANCE_DIR.mkdir(parents=True, exist_ok=True)


# Models to analyze
model_names = [
    "random_forest",
    "xgboost_model"
]


# Analyze each model
for model_name in model_names:

    print(f"\nAnalyzing {model_name}...")

    model_path = MODEL_DIR / f"{model_name}.joblib"
    model = joblib.load(model_path)

    # Get fitted preprocessing and classifier
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    # Get feature names after preprocessing
    feature_names = preprocessor.get_feature_names_out()

    # Get feature importance
    importances = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    # Sort features
    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    # Select top 15 features
    top_features = importance_df.head(15)

    print("\nTop 15 Important Features:")
    print(top_features.to_string(index=False))

    # Save full importance table
    csv_path = IMPORTANCE_DIR / f"{model_name}_importance.csv"
    importance_df.to_csv(csv_path, index=False)

    # Plot top 15 features
    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=top_features,
        x="Importance",
        y="Feature"
    )

    plt.title(f"Feature Importance - {model_name}")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()

    # Save figure
    figure_path = IMPORTANCE_DIR / f"{model_name}_importance.png"

    plt.savefig(figure_path, dpi=300)
    plt.close()

    print(f"\nTable saved: {csv_path}")
    print(f"Figure saved: {figure_path}")


print("\nFeature importance analysis completed successfully!")
