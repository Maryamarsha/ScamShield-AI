import pandas as pd
import numpy as np
import joblib
import time

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

# ==========================================
# 1. Project directories
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("SCAMSHIELD AI - JOB MODEL TRAINING")
print("=" * 60)

# ==========================================
# 2. Load training dataset
# ==========================================

train_df = pd.read_csv(
    DATA_DIR / "jobs_train.csv"
)

print("\nTraining dataset shape:")
print(train_df.shape)

TARGET = "fraudulent"

# ==========================================
# 3. Prepare target and text
# ==========================================

train_df["combined_text"] = (
    train_df["combined_text"]
    .fillna("")
    .astype(str)
)

y_train = train_df[TARGET].astype(int)

# ==========================================
# 4. Select numerical features
# ==========================================

numeric_candidates = [
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "title_length",
    "description_length",
    "company_profile_length",
    "requirements_length",
    "benefits_length",
    "text_length",
    "word_count",
    "combined_text_length",
    "combined_word_count",
    "missing_text_fields",
    "has_salary",
    "salary_available",
    "warning_indicator_count",
    "url_count",
    "email_count",
    "digit_count",
    "exclamation_count"
]

numeric_features = [
    col for col in numeric_candidates
    if col in train_df.columns
]

# ==========================================
# 5. Select categorical features
# ==========================================

categorical_candidates = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]

categorical_features = [
    col for col in categorical_candidates
    if col in train_df.columns
]

# Convert numeric columns safely

for col in numeric_features:
    train_df[col] = pd.to_numeric(
        train_df[col],
        errors="coerce"
    )

# Standardize categorical values

for col in categorical_features:
    train_df[col] = (
        train_df[col]
        .fillna("Unknown")
        .astype(str)
    )

# Select only approved input features

feature_columns = (
    ["combined_text"]
    + numeric_features
    + categorical_features
)

X_train = train_df[feature_columns].copy()

print("\nNumerical features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)

print("\nTotal input columns:")
print(len(feature_columns))

print("\nTarget distribution:")
print(y_train.value_counts())

# ==========================================
# 6. Build advanced preprocessing
# ==========================================

def build_preprocessor():

    transformers = [

        # Word-level TF-IDF

        (
            "word_tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                max_features=20000,
                min_df=2,
                sublinear_tf=True,
                dtype=np.float32
            ),
            "combined_text"
        ),

        # Character-level TF-IDF

        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=20000,
                min_df=3,
                sublinear_tf=True,
                dtype=np.float32
            ),
            "combined_text"
        )
    ]

    # Numerical preprocessing

    if numeric_features:

        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ])

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_features
            )
        )

    # Categorical preprocessing

    if categorical_features:

        categorical_pipeline = Pipeline([
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ])

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0
    )

# ==========================================
# 7. Define machine learning models
# ==========================================

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ),

    "Linear SVM":
        LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=5000,
            random_state=42
        )
}

# ==========================================
# 8. Stratified cross-validation
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
}

results = []

# ==========================================
# 9. Train and compare models
# ==========================================

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("Training:", model_name)
    print("=" * 60)

    start_time = time.time()

    pipeline = Pipeline([
        (
            "preprocessor",
            build_preprocessor()
        ),
        (
            "classifier",
            model
        )
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    elapsed_time = time.time() - start_time

    result = {
        "Model": model_name,

        "Accuracy":
            scores["test_accuracy"].mean(),

        "Precision":
            scores["test_precision"].mean(),

        "Recall":
            scores["test_recall"].mean(),

        "F1_Score":
            scores["test_f1"].mean(),

        "F1_Std":
            scores["test_f1"].std(),

        "ROC_AUC":
            scores["test_roc_auc"].mean(),

        "Average_Precision":
            scores["test_average_precision"].mean(),

        "Training_Time_Seconds":
            round(elapsed_time, 2)
    }

    results.append(result)

    print("\nCross-validation results:")

    for key, value in result.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.4f}")

        else:
            print(f"{key}: {value}")

# ==========================================
# 10. Compare all models
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1_Score",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(
    results_df.round(4)
    .to_string(index=False)
)

# Save model comparison

results_df.to_csv(
    REPORT_DIR / "job_model_comparison.csv",
    index=False
)

# ==========================================
# 11. Train best baseline model
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

print("\nBest baseline model:")
print(best_model_name)

best_pipeline = Pipeline([
    (
        "preprocessor",
        build_preprocessor()
    ),
    (
        "classifier",
        models[best_model_name]
    )
])

best_pipeline.fit(X_train, y_train)

# Save trained pipeline

joblib.dump(
    best_pipeline,
    MODEL_DIR / "job_baseline_model.pkl"
)

# Save input feature information

joblib.dump(
    {
        "feature_columns": feature_columns,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "best_model": best_model_name
    },
    MODEL_DIR / "job_feature_config.pkl"
)

print("\n" + "=" * 60)
print("Model comparison completed successfully!")
print("Best baseline model saved successfully!")
print("Feature configuration saved successfully!")
print("All training reports saved successfully!")
print("=" * 60)