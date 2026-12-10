
from pathlib import Path
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.model_selection import StratifiedKFold, cross_validate

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from xgboost import XGBClassifier


# ==========================================
# 1. Project Paths
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "outputs" / "part3_classification"
OUTPUT_DIR = ROOT / "outputs" / "part4_tuning"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Load Training Data Only
# ==========================================

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

print("Training data loaded successfully!")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)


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
# 4. Preprocessing Pipelines
# ==========================================

numeric_pipeline_scaled = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

numeric_pipeline_unscaled = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])


def create_preprocessor(scale_numeric=True):

    numeric_pipeline = (
        numeric_pipeline_scaled
        if scale_numeric
        else numeric_pipeline_unscaled
    )

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])


# ==========================================
# 5. Define Seven Models
# ==========================================

models = {

    "logistic_regression": Pipeline([
        ("preprocessor", create_preprocessor(True)),
        ("classifier", LogisticRegression(max_iter=2000))
    ]),

    "svm": Pipeline([
        ("preprocessor", create_preprocessor(True)),
        ("classifier", SVC())
    ]),

    "random_forest": Pipeline([
        ("preprocessor", create_preprocessor(False)),
        ("classifier", RandomForestClassifier(
            random_state=42,
            n_jobs=1
        ))
    ]),

    "decision_tree": Pipeline([
        ("preprocessor", create_preprocessor(False)),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ]),

    "knn": Pipeline([
        ("preprocessor", create_preprocessor(True)),
        ("classifier", KNeighborsClassifier(n_neighbors=5))
    ]),

    "naive_bayes": Pipeline([
        ("preprocessor", create_preprocessor(True)),
        ("classifier", GaussianNB())
    ]),

    "xgboost_model": Pipeline([
        ("preprocessor", create_preprocessor(False)),
        ("classifier", XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            eval_metric="logloss",
            n_jobs=1
        ))
    ])
}


# ==========================================
# 6. Stratified 5-Fold Cross Validation
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==========================================
# 7. Evaluation Metrics
# ==========================================

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}


# ==========================================
# 8. Run Cross Validation
# ==========================================

results = []

for model_name, model in models.items():

    print(f"\nEvaluating: {model_name}")

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False
    )

    results.append({
        "Model": model_name,

        "Accuracy Mean": scores["test_accuracy"].mean(),
        "Accuracy Std": scores["test_accuracy"].std(),

        "Precision Mean": scores["test_precision"].mean(),
        "Precision Std": scores["test_precision"].std(),

        "Recall Mean": scores["test_recall"].mean(),
        "Recall Std": scores["test_recall"].std(),

        "F1 Mean": scores["test_f1"].mean(),
        "F1 Std": scores["test_f1"].std()
    })


# ==========================================
# 9. Save Results
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Mean",
    ascending=False
)

output_file = OUTPUT_DIR / "cross_validation.csv"

results_df.to_csv(output_file, index=False)

print("\nSeven Models Cross Validation Results:")
print(results_df.round(4).to_string(index=False))

print("\nBest Model:")
print(results_df.iloc[0]["Model"])

print("\nResults saved successfully!")
print(output_file)
