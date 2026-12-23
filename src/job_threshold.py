import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve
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
# 2. Main function
# ==========================================

def main():

    print("=" * 60)
    print("SCAMSHIELD AI - THRESHOLD OPTIMIZATION")
    print("=" * 60)

    # Load optimized machine learning pipeline

    model = joblib.load(
        MODEL_DIR / "job_tuned_model.pkl"
    )

    config = joblib.load(
        MODEL_DIR / "job_feature_config.pkl"
    )

    print("\nOptimized model loaded successfully!")


    # ==========================================
    # 3. Load training dataset
    # ==========================================

    df = pd.read_csv(
        DATA_DIR / "jobs_train.csv"
    )

    feature_columns = config["feature_columns"]

    X = df[feature_columns].copy()

    y = df["fraudulent"].astype(int)

    X["combined_text"] = (
        X["combined_text"]
        .fillna("")
        .astype(str)
    )

    for column in config["numeric_features"]:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    for column in config["categorical_features"]:

        X[column] = (
            X[column]
            .fillna("Unknown")
            .astype(str)
        )

    print("\nTraining advertisements:", len(X))


    # ==========================================
    # 4. Cross-validation
    # ==========================================

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    print("\nGenerating cross-validated scores...")
    print("Please wait for five training folds.")

    scores = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        method="decision_function",
        n_jobs=1,
        verbose=2
    )

    print("\nDecision scores generated successfully!")


    # ==========================================
    # 5. Default threshold evaluation
    # ==========================================

    default_threshold = 0.0

    default_predictions = (
        scores > default_threshold
    ).astype(int)


    # ==========================================
    # 6. Calculate possible thresholds
    # ==========================================

    precision, recall, thresholds = (
        precision_recall_curve(y, scores)
    )

    precision = precision[:-1]
    recall = recall[:-1]

    f1_values = (
        2 * precision * recall
        / (precision + recall + 1e-12)
    )

    threshold_results = pd.DataFrame({

        "Threshold": thresholds,

        "Precision": precision,

        "Recall": recall,

        "F1_Score": f1_values

    })


    # ==========================================
    # 7. Select best threshold
    # ==========================================

    minimum_precision = 0.88

    default_precision = precision_score(
        y, default_predictions, zero_division=0
    )

    default_f1 = f1_score(
        y, default_predictions
    )

    eligible = threshold_results[
        threshold_results["Precision"]
        >= minimum_precision
    ]

    # Keep default if no eligible option improves F1

    best_threshold = default_threshold
    optimized_predictions = default_predictions.copy()
    use_default = True

    if not eligible.empty:

        best_row = eligible.loc[
            eligible["F1_Score"].idxmax()
        ]

        if (
            best_row["F1_Score"] > default_f1
            or default_precision < minimum_precision
        ):

            best_threshold = float(
                best_row["Threshold"]
            )

            optimized_predictions = (
                scores >= best_threshold
            ).astype(int)

            use_default = False

    print("\nBest selected threshold:")
    print(best_threshold)


    # ==========================================
    # 8. Performance evaluation
    # ==========================================

    def calculate_metrics(predictions):

        return {

            "Accuracy": accuracy_score(
                y, predictions
            ),

            "Precision": precision_score(
                y, predictions,
                zero_division=0
            ),

            "Recall": recall_score(
                y, predictions,
                zero_division=0
            ),

            "F1_Score": f1_score(
                y, predictions,
                zero_division=0
            )
        }

    before = calculate_metrics(
        default_predictions
    )

    after = calculate_metrics(
        optimized_predictions
    )


    # ==========================================
    # 9. Display comparison
    # ==========================================

    print("\n" + "=" * 60)
    print("DEFAULT THRESHOLD PERFORMANCE")
    print("=" * 60)

    for metric, value in before.items():

        print(f"{metric}: {value * 100:.2f}%")

    print("\n" + "=" * 60)
    print("OPTIMIZED THRESHOLD PERFORMANCE")
    print("=" * 60)

    for metric, value in after.items():

        print(f"{metric}: {value * 100:.2f}%")

    print("\nPERFORMANCE CHANGES")

    for metric in before:

        difference = (
            after[metric] - before[metric]
        ) * 100

        print(
            f"{metric}: "
            f"{difference:+.2f} percentage points"
        )


    # ==========================================
    # 10. Save threshold configuration
    # ==========================================

    joblib.dump(
        {
            "threshold": best_threshold,
            "minimum_precision": minimum_precision,
            "use_default": use_default,
            "comparison": ">" if use_default else ">=",
            "metrics": after
        },
        MODEL_DIR / "job_threshold.pkl"
    )


    # ==========================================
    # 11. Save reports
    # ==========================================

    threshold_results.to_csv(
        REPORT_DIR / "job_threshold_results.csv",
        index=False
    )

    comparison = pd.DataFrame(
        [before, after],
        index=["Default", "Optimized"]
    )

    comparison.to_csv(
        REPORT_DIR / "job_threshold_comparison.csv"
    )


    # ==========================================
    # 12. Generate optimization graph
    # ==========================================

    plt.figure(figsize=(12, 7))

    plt.plot(
        thresholds,
        precision,
        label="Precision",
        color="#2563eb"
    )

    plt.plot(
        thresholds,
        recall,
        label="Recall",
        color="#16a34a"
    )

    plt.plot(
        thresholds,
        f1_values,
        label="F1 Score",
        color="#9333ea"
    )

    plt.axvline(
        best_threshold,
        color="red",
        linestyle="--",
        label=f"Selected Threshold: {best_threshold:.4f}"
    )

    plt.axvline(
        0,
        color="black",
        linestyle=":",
        label="Default Threshold"
    )

    plt.xlabel("Decision Threshold")
    plt.ylabel("Performance Score")
    plt.title("ScamShield AI - Threshold Optimization")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "job_threshold_optimization.png",
        dpi=300
    )

    plt.close()

    print("\n" + "=" * 60)
    print("THRESHOLD OPTIMIZATION COMPLETED!")
    print("=" * 60)

    print("Best threshold saved successfully!")
    print("Performance comparison saved successfully!")
    print("Optimization graph saved successfully!")
    print("Testing dataset remains untouched.")


# ==========================================
# 13. Execute program
# ==========================================

if __name__ == "__main__":
    main()