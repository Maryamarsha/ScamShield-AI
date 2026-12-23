import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    cross_validate,
    StratifiedKFold
)

# Load training dataset
train_df = pd.read_csv(
    "data/processed/sms_train.csv"
)

# Separate messages and labels
X_train = train_df["message"]
y_train = train_df["label"]

# Define machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Naive Bayes": MultinomialNB(),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Define 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define evaluation metrics
scoring = [
    "accuracy",
    "precision",
    "recall",
    "f1"
]

# Store model comparison results
results = []

# Compare all three models
for name, model in models.items():

    print("\nEvaluating:", name)

    # Create end-to-end pipeline
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2)
        )),
        ("classifier", model)
    ])

    # Perform cross-validation
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    # Store average performance
    results.append({
        "Model": name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1 Score": scores["test_f1"].mean()
    })

# Create comparison table
results_df = pd.DataFrame(results)

# Sort models by F1 score
results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

# Display results
print("\nMODEL COMPARISON:")
print(results_df.to_string(index=False))

# Save comparison results
results_df.to_csv(
    "reports/sms_model_comparison.csv",
    index=False
)

print("\nBest baseline model:")
print(results_df.iloc[0]["Model"])

print("\nModel comparison completed successfully!")