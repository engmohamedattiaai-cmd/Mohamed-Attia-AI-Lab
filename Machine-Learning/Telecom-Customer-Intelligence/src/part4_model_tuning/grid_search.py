
from pathlib import Path
import time
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression


# ==========================================
# 1. Project Paths
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "outputs" / "part3_classification"
OUTPUT_DIR = ROOT / "outputs" / "part4_tuning"
MODEL_DIR = ROOT / "models" / "part4_tuned"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Load Training Data Only
# ==========================================

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

print("Training data loaded successfully!")
print("X_train shape:", X_train.shape)


# ==========================================
# 3. Identify Features
# ==========================================

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()


# ==========================================
# 4. Create Preprocessing Pipeline
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])


# ==========================================
# 5. Define Logistic Regression Pipeline
# ==========================================

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])


# ==========================================
# 6. Define 3 Hyperparameters
# ==========================================

param_grid = {
    "classifier__C": [0.1, 1, 10],
    "classifier__class_weight": [None, "balanced"],
    "classifier__solver": ["lbfgs", "liblinear"]
}


# ==========================================
# 7. Stratified 5-Fold Cross Validation
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==========================================
# 8. Run Grid Search
# ==========================================

print("\nStarting Grid Search: Logistic Regression")

start_time = time.time()

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    refit=True,
    verbose=1
)

grid_search.fit(X_train, y_train)

elapsed_time = time.time() - start_time


# ==========================================
# 9. Display Results
# ==========================================

print("\nGrid Search Results")
print("-------------------")

print("Best F1-Score:", grid_search.best_score_)
print("Best Parameters:", grid_search.best_params_)
print("Execution Time:", round(elapsed_time, 2), "seconds")

print("Total Combinations:", len(grid_search.cv_results_["params"]))
print("Total Fits:", len(grid_search.cv_results_["params"]) * 5)


# ==========================================
# 10. Save Best Model
# ==========================================

model_path = MODEL_DIR / "logistic_regression_grid_search.joblib"

joblib.dump(grid_search.best_estimator_, model_path)


# ==========================================
# 11. Save Results
# ==========================================

results_df = pd.DataFrame([{
    "Model": "logistic_regression",
    "Best F1-Score": grid_search.best_score_,
    "Best Parameters": str(grid_search.best_params_),
    "Execution Time (seconds)": elapsed_time,
    "Combinations": len(grid_search.cv_results_["params"]),
    "Total Fits": len(grid_search.cv_results_["params"]) * 5
}])

output_file = OUTPUT_DIR / "grid_search_results.csv"
results_df.to_csv(output_file, index=False)

print("\nBest model saved:", model_path)
print("Results saved:", output_file)
