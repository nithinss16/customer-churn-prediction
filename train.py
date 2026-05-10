import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load data ──────────────────────────────────────────────────
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
print("Loaded:", df.shape)

# ── 2. Fix TotalCharges ───────────────────────────────────────────
# TotalCharges is a string with some spaces — convert to numeric
# Spaces become NaN, then we fill with 0 (new customers, no charges yet)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(0)
print("TotalCharges fixed. Nulls:", df['TotalCharges'].isnull().sum())

# ── 3. Drop customerID (not useful for prediction) ────────────────
df = df.drop('customerID', axis=1)

# ── 4. Encode target variable ─────────────────────────────────────
# Churn: Yes -> 1, No -> 0
df['Churn'] = (df['Churn'] == 'Yes').astype(int)
print("Churn encoded. Distribution:")
print(df['Churn'].value_counts())

# ── 5. Encode categorical columns ─────────────────────────────────
# Convert all text columns to numbers
categorical_cols = df.select_dtypes(include='object').columns
print(f"\nEncoding {len(categorical_cols)} categorical columns:")
print(categorical_cols.tolist())

le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

print("Encoding done.")

# ── 6. Feature engineering ────────────────────────────────────────
# Create new features that might help the model
df['AvgMonthlyCharges'] = df['TotalCharges'] / (df['tenure'] + 1)
df['ChargePerService'] = df['MonthlyCharges'] / (df['tenure'] + 1)
print("Feature engineering done.")

# ── 7. Split features and target ─────────────────────────────────
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

# ── 8. Train three models ─────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    'XGBoost': xgb.XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        scale_pos_weight=len(y[y == 0])/len(y[y == 1])
    )
}

print("\n" + "="*60)
print("MODEL RESULTS")
print("="*60)

results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    results[name] = {'model': model, 'auc': auc}

    print(f"{name} - AUC-ROC: {auc:.4f}")
    print(classification_report(y_test, y_pred,
          target_names=['Stay', 'Churn']))

best = max(results, key=lambda x: results[x]['auc'])
print(f"\nBest model: {best} (AUC: {results[best]['auc']:.4f})")
