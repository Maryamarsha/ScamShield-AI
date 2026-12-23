import pandas as pd

# Load original dataset
df = pd.read_csv(
    "data/raw/sms_spam.tsv",
    sep="\t",
    header=None,
    names=["label", "message"]
)

print("Original dataset shape:", df.shape)

# Remove missing values
df = df.dropna()

# Remove extra spaces
df["message"] = df["message"].str.strip()

# Remove empty messages
df = df[df["message"] != ""]

# Remove duplicate rows
df = df.drop_duplicates()

# Remove messages with conflicting labels
conflicts = df.groupby("message")["label"].transform("nunique")
df = df[conflicts == 1].copy()

# Convert labels into numbers
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Reset index
df = df.reset_index(drop=True)

# Display cleaned dataset
print("\nCleaned dataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nFirst 5 cleaned rows:")
print(df.head())

# Save cleaned dataset
df.to_csv(
    "data/processed/sms_cleaned.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")