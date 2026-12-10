
import os
import time
import pandas as pd

from scipy.stats import randint

from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

import joblib


# Project paths
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

DATA_DIR = os.path.join(PROJECT_ROOT, "outputs", "part3_classification")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "part4_tuning")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "part4_tuned")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# Load training data
X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).iloc[:, 0]

print("Training data loaded successfully!")
print("X_train shape:", X_train.shape)


# Identify numerical and categorical columns
numeric_selector = make_column_selector(dtype_include="number")
categorical_selector = make_column_selector(
    dtype_include=["object", "category", "bool"]
)


# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])


# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# Combine preprocessing
preprocessor = ColumnTransformer([
    ("numerical", numeric_pipeline, numeric_selector),
    ("categorical", categorical_pipeline, categorical_selector)
])


# Complete pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        random_state=42,
        n_jobs=1
    ))
])


# Hyperparameter distributions
param_distributions = {
    "classifier__n_estimators": randint(100, 501),
    "classifier__max_depth": [None, 10, 20, 30, 40],
    "classifier__min_samples_split": randint(2, 11),
    "classifier__min_samples_leaf": randint(1, 6),
    "classifier__max_features": ["sqrt", "log2"],
    "classifier__class_weight": [None, "balanced", "balanced_subsample"]
}


# Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Randomized Search
random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=30,
    scoring="f1",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1,
    refit=True
)


print("\nStarting Randomized Search: Random Forest")

start_time = time.time()
random_search.fit(X_train, y_train)
execution_time = time.time() - start_time


# Display results
print("\nRandomized Search Results")
print("-------------------------")
print("Best F1-Score:", random_search.best_score_)
print("Best Parameters:", random_search.best_params_)
print("Execution Time:", round(execution_time, 2), "seconds")
print("Total Combinations:", random_search.n_iter)
print("Total Fits:", random_search.n_iter * cv.get_n_splits())


# Save best model
model_path = os.path.join(
    MODEL_DIR,
    "random_forest_randomized_search.joblib"
)

joblib.dump(random_search.best_estimator_, model_path)


# Save results
results = pd.DataFrame([{
    "Model": "random_forest",
    "Best_F1_Score": random_search.best_score_,
    "Execution_Time_Seconds": round(execution_time, 2),
    "Iterations": random_search.n_iter,
    "Total_Fits": random_search.n_iter * cv.get_n_splits(),
    "Best_Parameters": str(random_search.best_params_)
}])

results_path = os.path.join(
    OUTPUT_DIR,
    "randomized_search_results.csv"
)

results.to_csv(results_path, index=False)

print("\nBest model saved:", model_path)
print("Results saved:", results_path)
print("\nRandomized Search completed successfully!")
