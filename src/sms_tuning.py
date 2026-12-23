import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold


# Load training dataset
train_df = pd.read_csv(
    "data/processed/sms_train.csv"
)

X_train = train_df["message"]
y_train = train_df["label"]


# Create pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression())
])


# Define hyperparameter combinations
param_grid = [

    # Logistic Regression
    {
        "tfidf__ngram_range": [(1, 1), (1, 2)],

        "classifier": [
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        ],

        "classifier__C": [0.1, 1, 10],

        "classifier__class_weight": [
            None, "balanced"
        ]
    },

    # Naive Bayes
    {
        "tfidf__ngram_range": [(1, 1), (1, 2)],

        "classifier": [
            MultinomialNB()
        ],

        "classifier__alpha": [
            0.1, 0.5, 1.0
        ]
    },

    # Random Forest
    {
        "tfidf__ngram_range": [(1, 1), (1, 2)],

        "classifier": [
            RandomForestClassifier(
                random_state=42
            )
        ],

        "classifier__n_estimators": [
            50, 100, 200
        ],

        "classifier__max_depth": [
            None, 30
        ],

        "classifier__class_weight": [
            None, "balanced"
        ]
    }
]


# Define cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Create GridSearchCV
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring={
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1"
    },
    refit="f1",
    cv=cv,
    n_jobs=2,
    verbose=2
)


# Start hyperparameter tuning
print("Starting hyperparameter tuning...")

grid_search.fit(X_train, y_train)


# Display best results
print("\nBest model:")

print(
    grid_search.best_estimator_
    .named_steps["classifier"]
)


print("\nBest hyperparameters:")
print(grid_search.best_params_)


print("\nBest cross-validation F1-score:")
print(grid_search.best_score_)


# Save all tuning results
results = pd.DataFrame(
    grid_search.cv_results_
)

results = results.sort_values(
    by="rank_test_f1"
)

results.to_csv(
    "reports/sms_tuning_results.csv",
    index=False
)


# Save best trained pipeline
joblib.dump(
    grid_search.best_estimator_,
    "models/sms_best_model.pkl"
)


print("\nHyperparameter tuning completed!")
print("Best model saved successfully!")