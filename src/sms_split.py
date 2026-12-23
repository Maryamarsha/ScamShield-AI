import pandas as pd
from sklearn.model_selection import train_test_split

# Load cleaned dataset
df = pd.read_csv("data/processed/sms_cleaned.csv")

# Separate input features and target labels
X = df["message"]
y = df["label"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create training dataset
train_df = pd.DataFrame({
    "message": X_train,
    "label": y_train
})

# Create testing dataset
test_df = pd.DataFrame({
    "message": X_test,
    "label": y_test
})

# Save both datasets
train_df.to_csv(
    "data/processed/sms_train.csv",
    index=False
)

test_df.to_csv(
    "data/processed/sms_test.csv",
    index=False
)

# Display results
print("Total messages:", len(df))
print("Training messages:", len(train_df))
print("Testing messages:", len(test_df))

print("\nTraining label distribution:")
print(train_df["label"].value_counts())

print("\nTesting label distribution:")
print(test_df["label"].value_counts())

print("\nTraining and testing datasets saved successfully!")