import pandas as pd

# Load the dataset
df = pd.read_csv(
    "data/raw/sms_spam.tsv",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Display the first five rows
print("\nFirst 5 rows:")
print(df.head())

# Display dataset dimensions
print("\nDataset shape:")
print(df.shape)

# Display column names
print("\nColumn names:")
print(df.columns)

# Display dataset information
print("\nDataset information:")
df.info()

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Count spam and normal messages
print("\nLabel distribution:")
print(df["label"].value_counts())