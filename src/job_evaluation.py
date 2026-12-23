import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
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
# 2. Load optimized model
# ==========================================

print("=" * 60)
print("SCAMSHIELD AI - FINAL JOB MODEL EVALUATION")
print("=" * 60)

model = joblib.load(
    MODEL_DIR / "job_tuned_model.pkl"
)

config = joblib.load(
    MODEL_DIR / "job_feature_config.pkl"
)

threshold_config = joblib.load(
    MODEL_DIR / "job_threshold.pkl"
)

threshold = threshold_config["threshold"]

print("\nModel loaded successfully!")

print("\nSelected classifier:")
print(model.named_steps["classifier"])

print("\nOptimized threshold:", threshold)


# ==========================================
# 3. Load unseen testing dataset
# ==========================================

test_df = pd.read_csv(
    DATA_DIR / "jobs_test.csv"
)

print("\nTesting dataset shape:")
print(test_df.shape)

feature_columns = config["feature_columns"]

X_test = test_df[feature_columns].copy()

y_test = test_df["fraudulent"].astype(int)


# ==========================================
# 4. Prepare testing features
# ==========================================

X_test["combined_text"] = (
    X_test["combined_text"]
    .fillna("")
    .astype(str)
)

for column in config["numeric_features"]:

    X_test[column] = pd.to_numeric(
        X_test[column],
        errors="coerce"
    )

for column in config["categorical_features"]:

    X_test[column] = (
        X_test[column]
        .fillna("Unknown")
        .astype(str)
    )

print("\nTotal testing advertisements:")
print(len(X_test))

print("\nActual class distribution:")
print(y_test.value_counts())


# ==========================================
# 5. Generate predictions
# ==========================================

decision_scores = model.decision_function(
    X_test
)

# Apply previously optimized threshold

if threshold_config["use_default"]:

    y_pred = (
        decision_scores > threshold
    ).astype(int)

else:

    y_pred = (
        decision_scores >= threshold
    ).astype(int)


# ==========================================
# 6. Calculate evaluation metrics
# ==========================================

accuracy = accuracy_score(
    y_test, y_pred
)

precision = precision_score(
    y_test, y_pred,
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test, decision_scores
)

average_precision = average_precision_score(
    y_test, decision_scores
)


# ==========================================
# 7. Display final performance
# ==========================================

print("\n" + "=" * 60)
print("FINAL TESTING PERFORMANCE")
print("=" * 60)

print(f"Accuracy:          {accuracy * 100:.2f}%")

print(f"Precision:         {precision * 100:.2f}%")

print(f"Recall:            {recall * 100:.2f}%")

print(f"F1 Score:          {f1 * 100:.2f}%")

print(f"ROC-AUC:           {roc_auc * 100:.2f}%")

print(
    f"Average Precision: "
    f"{average_precision * 100:.2f}%"
)


# ==========================================
# 8. Classification report
# ==========================================

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Legitimate",
            "Fraudulent"
        ],
        digits=4,
        zero_division=0
    )
)

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=[
        "Legitimate",
        "Fraudulent"
    ],
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    REPORT_DIR / "job_classification_report.csv"
)


# ==========================================
# 9. Confusion matrix
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

print("\nCONFUSION MATRIX")
print(cm)

print("\nCorrectly detected legitimate jobs:", tn)

print("Incorrectly flagged legitimate jobs:", fp)

print("Missed fraudulent jobs:", fn)

print("Correctly detected fraudulent jobs:", tp)

print("\nTotal correct predictions:", tn + tp)

print("Total incorrect predictions:", fp + fn)


# ==========================================
# 10. Save confusion matrix graph
# ==========================================

fig, ax = plt.subplots(figsize=(8, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Legitimate",
        "Fraudulent"
    ]
)

display.plot(
    cmap="Blues",
    ax=ax,
    values_format="d"
)

plt.title(
    "ScamShield AI - Job Detection Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "job_confusion_matrix.png",
    dpi=300
)

plt.close()


# ==========================================
# 11. Generate ROC curve
# ==========================================

fpr, tpr, _ = roc_curve(
    y_test,
    decision_scores
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    color="#2563eb",
    linewidth=2,
    label=f"ROC-AUC = {roc_auc:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ScamShield AI - ROC Curve")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "job_roc_curve.png",
    dpi=300
)

plt.close()


# ==========================================
# 12. Generate precision-recall curve
# ==========================================

pr_precision, pr_recall, _ = (
    precision_recall_curve(
        y_test,
        decision_scores
    )
)

plt.figure(figsize=(8, 6))

plt.plot(
    pr_recall,
    pr_precision,
    color="#16a34a",
    linewidth=2,
    label=f"Average Precision = {average_precision:.4f}"
)

plt.axhline(
    y=y_test.mean(),
    linestyle="--",
    color="gray",
    label="Class Prevalence"
)

plt.scatter(
    recall,
    precision,
    color="red",
    s=70,
    label="Selected Threshold"
)

plt.xlabel("Recall")

plt.ylabel("Precision")

plt.title(
    "ScamShield AI - Precision Recall Curve"
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "job_precision_recall_curve.png",
    dpi=300
)

plt.close()


# ==========================================
# 13. Generate performance comparison graph
# ==========================================

metric_names = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC",
    "Avg Precision"
]

metric_values = [
    accuracy * 100,
    precision * 100,
    recall * 100,
    f1 * 100,
    roc_auc * 100,
    average_precision * 100
]

plt.figure(figsize=(11, 6))

bars = plt.bar(
    metric_names,
    metric_values,
    color=[
        "#2563eb",
        "#16a34a",
        "#f59e0b",
        "#9333ea",
        "#0891b2",
        "#e11d48"
    ]
)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

plt.ylim(0, 110)

plt.ylabel("Performance (%)")

plt.title(
    "ScamShield AI - Final Job Detection Performance"
)

plt.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "job_final_performance.png",
    dpi=300
)

plt.close()


# ==========================================
# 14. Save final evaluation metrics
# ==========================================

metrics = pd.DataFrame([{

    "Model": "Optimized Linear SVM",

    "Accuracy": accuracy,

    "Precision": precision,

    "Recall": recall,

    "F1_Score": f1,

    "ROC_AUC": roc_auc,

    "Average_Precision": average_precision,

    "Threshold": threshold,

    "True_Negatives": tn,

    "False_Positives": fp,

    "False_Negatives": fn,

    "True_Positives": tp,

    "Total_Testing_Records": len(y_test)

}])

metrics.to_csv(
    REPORT_DIR / "job_final_metrics.csv",
    index=False
)


# ==========================================
# 15. Final output
# ==========================================

print("\n" + "=" * 60)
print("FINAL MODEL EVALUATION COMPLETED!")
print("=" * 60)

print("Classification report saved successfully!")
print("Confusion matrix saved successfully!")
print("ROC curve saved successfully!")
print("Precision-recall curve saved successfully!")
print("Performance graph saved successfully!")
print("Final evaluation metrics saved successfully!")

print("\nFINAL RESULTS SUMMARY")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")
print(f"ROC-AUC:   {roc_auc * 100:.2f}%")