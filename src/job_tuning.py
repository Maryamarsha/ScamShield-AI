import pandas as pd
import joblib

from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.base import clone
from sklearn.svm import LinearSVC

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)


# ==========================================
# 1. Project directories
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. Main tuning function
# ==========================================

def main():

    print("=" * 60)
    print("SCAMSHIELD AI - JOB MODEL OPTIMIZATION")
    print("=" * 60)

    # Load existing baseline pipeline
    baseline = joblib.load(
        MODEL_DIR / "job_baseline_model.pkl"
    )

    # Load saved feature configuration
    config = joblib.load(
        MODEL_DIR / "job_feature_config.pkl"
    )

    print("\nExisting best model:")
    print(config["best_model"])

    # Verify model type
    if not isinstance(
        baseline.named_steps["classifier"],
        LinearSVC
    ):
        raise ValueError(
            "Expected Linear SVM baseline model."
        )


    # ==========================================
    # 3. Load training dataset
    # ==========================================

    train_df = pd.read_csv(
        DATA_DIR / "jobs_train.csv"
    )

    print("\nTraining dataset shape:")
    print(train_df.shape)

    feature_columns = config["feature_columns"]

    numeric_features = config["numeric_features"]

    categorical_features = config[
        "categorical_features"
    ]

    # Prevent target leakage
    if "fraudulent" in feature_columns:
        raise ValueError(
            "Target column found in input features!"
        )

    # Verify feature compatibility
    if list(baseline.feature_names_in_) != feature_columns:
        raise ValueError(
            "Feature configuration mismatch!"
        )


    # ==========================================
    # 4. Prepare input features
    # ==========================================

    X_train = train_df[feature_columns].copy()

    y_train = train_df["fraudulent"].astype(int)

    X_train["combined_text"] = (
        X_train["combined_text"]
        .fillna("")
        .astype(str)
    )

    # Handle numerical features
    for column in numeric_features:

        X_train[column] = pd.to_numeric(
            X_train[column],
            errors="coerce"
        )

    # Handle categorical features
    for column in categorical_features:

        X_train[column] = (
            X_train[column]
            .fillna("Unknown")
            .astype(str)
        )

    print("\nTotal training advertisements:")
    print(len(X_train))

    print("\nTotal input features:")
    print(len(feature_columns))

    print("\nTraining class distribution:")
    print(y_train.value_counts())


    # ==========================================
    # 5. Clone existing pipeline
    # ==========================================

    pipeline = clone(baseline)

    pipeline.set_params(
        classifier__max_iter=20000
    )

    print("\nExisting pipeline loaded successfully!")


    # ==========================================
    # 6. Define hyperparameter combinations
    # ==========================================

    param_grid = {

        # Word-level TF-IDF optimization
        "preprocessor__word_tfidf__ngram_range": [
            (1, 2),
            (1, 1)
        ],

        # SVM regularization
        "classifier__C": [
            1.0,
            0.25,
            4.0
        ],

        # Class imbalance optimization
        "classifier__class_weight": [
            "balanced",
            {0: 1, 1: 5},
            None
        ]
    }


    # ==========================================
    # 7. Stratified cross-validation
    # ==========================================

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )


    # ==========================================
    # 8. Evaluation metrics
    # ==========================================

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision"
    }


    # ==========================================
    # 9. GridSearchCV optimization
    # ==========================================

    print("\nStarting advanced hyperparameter tuning...")
    print("Total combinations: 18")
    print("Cross-validation folds: 5")
    print("Total cross-validation fits: 90")

    # Temporary caching to reduce repeated work
    with TemporaryDirectory(
        prefix="scamshield_cache_"
    ) as cache_dir:

        pipeline.memory = cache_dir

        grid_search = GridSearchCV(

            estimator=pipeline,

            param_grid=param_grid,

            scoring=scoring,

            refit="f1",

            cv=cv,

            n_jobs=1,

            verbose=2,

            error_score="raise"
        )

        # Start model optimization
        grid_search.fit(
            X_train,
            y_train
        )

        # Retrieve best trained pipeline
        best_pipeline = grid_search.best_estimator_

        # Remove temporary cache dependency
        best_pipeline.memory = None


    # ==========================================
    # 10. Display best hyperparameters
    # ==========================================

    print("\n" + "=" * 60)
    print("BEST HYPERPARAMETERS")
    print("=" * 60)

    for parameter, value in (
        grid_search.best_params_.items()
    ):
        print(f"{parameter}: {value}")

    print("\nBest cross-validation F1-score:")

    print(
        f"{grid_search.best_score_ * 100:.2f}%"
    )


    # ==========================================
    # 11. Save complete tuning results
    # ==========================================

    results = pd.DataFrame(
        grid_search.cv_results_
    )

    sorted_results = results.sort_values(
        by="rank_test_f1"
    )

    sorted_results.to_csv(
        REPORT_DIR / "job_tuning_results.csv",
        index=False
    )


    # ==========================================
    # 12. Compare baseline and selected model
    # ==========================================

    best_index = grid_search.best_index_

    # First candidate uses baseline settings
    baseline_index = 0

    comparison = pd.DataFrame({

        "Model": [
            "Baseline Settings",
            "Optimized Linear SVM"
        ],

        "Accuracy": [
            results.loc[
                baseline_index, "mean_test_accuracy"
            ],
            results.loc[
                best_index, "mean_test_accuracy"
            ]
        ],

        "Precision": [
            results.loc[
                baseline_index, "mean_test_precision"
            ],
            results.loc[
                best_index, "mean_test_precision"
            ]
        ],

        "Recall": [
            results.loc[
                baseline_index, "mean_test_recall"
            ],
            results.loc[
                best_index, "mean_test_recall"
            ]
        ],

        "F1_Score": [
            results.loc[
                baseline_index, "mean_test_f1"
            ],
            results.loc[
                best_index, "mean_test_f1"
            ]
        ],

        "ROC_AUC": [
            results.loc[
                baseline_index, "mean_test_roc_auc"
            ],
            results.loc[
                best_index, "mean_test_roc_auc"
            ]
        ],

        "Average_Precision": [
            results.loc[
                baseline_index,
                "mean_test_average_precision"
            ],
            results.loc[
                best_index,
                "mean_test_average_precision"
            ]
        ]
    })

    # Save comparison report
    comparison.to_csv(
        REPORT_DIR / "job_tuning_comparison.csv",
        index=False
    )


    # ==========================================
    # 13. Display optimized performance
    # ==========================================

    print("\n" + "=" * 60)
    print("OPTIMIZED MODEL PERFORMANCE")
    print("=" * 60)

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision"
    ]

    for metric in metrics:

        value = comparison.loc[1, metric]

        print(f"{metric}: {value * 100:.2f}%")


    # ==========================================
    # 14. Calculate performance changes
    # ==========================================

    print("\n" + "=" * 60)
    print("PERFORMANCE CHANGES")
    print("=" * 60)

    for metric in metrics:

        old_score = comparison.loc[0, metric]

        new_score = comparison.loc[1, metric]

        difference = (new_score - old_score) * 100

        print(
            f"{metric}: "
            f"{difference:+.2f} percentage points"
        )


    # ==========================================
    # 15. Save optimized pipeline
    # ==========================================

    joblib.dump(
        best_pipeline,
        MODEL_DIR / "job_tuned_model.pkl"
    )

    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING COMPLETED!")
    print("=" * 60)

    print("Optimized model saved successfully!")
    print("Tuning results saved successfully!")
    print("Comparison report saved successfully!")

    print("\nOriginal baseline model preserved.")
    print("Testing dataset remains untouched.")


# ==========================================
# 16. Execute program
# ==========================================

if __name__ == "__main__":
    main()