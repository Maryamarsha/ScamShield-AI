import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)

# Load the best trained pipeline
model = joblib.load("models/sms_best_model.pkl")

print("Best selected model:")
print(model.named_steps["classifier"])

# Load unseen testing dataset
test_df = pd.read_csv(
    "data/processed/sms_test.csv"
)

X_test = test_df["message"]
y_test = test_df["label"]

# Generate predictions
y_pred = model.predict(X_test)

# Generate spam probability estimates
y_prob = model.predict_proba(X_test)[:, 1]

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

# Display final results
print("\nFINAL TEST RESULTS")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {auc:.4f}")

# Display classification report
print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Ham", "Spam"]
))

# Save classification report
report = classification_report(
    y_test,
    y_pred,
    target_names=["Ham", "Spam"],
    output_dict=True
)

pd.DataFrame(report).transpose().to_csv(
    "reports/sms_classification_report.csv"
)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Ham", "Spam"]
)

display.plot(cmap="Blues")

plt.title("SMS Detection - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "reports/sms_confusion_matrix.png",
    dpi=300
)

plt.close()

# Generate ROC curve
fpr, tpr, thresholds = roc_curve(
    y_test,
    y_prob
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {auc:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("SMS Detection - ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/sms_roc_curve.png",
    dpi=300
)

plt.close()

# Save final evaluation metrics
metrics = pd.DataFrame([{
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC-AUC": auc
}])

metrics.to_csv(
    "reports/sms_final_metrics.csv",
    index=False
)

print("\nFinal model evaluation completed!")
print("All evaluation reports saved successfully!")