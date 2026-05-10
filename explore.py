import pandas as pd

# Load data
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nChurn distribution:")
print(df['Churn'].value_counts())

print("\nChurn percentage:")
print(df['Churn'].value_counts(normalize=True) * 100)

print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nTotalCharges unique problem check:")
print(df['TotalCharges'].dtype)
print(df['TotalCharges'].head(10))
