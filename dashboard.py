import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import shap
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load and prepare data ──────────────────────────────────────
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(0)

customer_ids = df['customerID'].copy()
df = df.drop('customerID', axis=1)
df['Churn'] = (df['Churn'] == 'Yes').astype(int)

categorical_cols = df.select_dtypes(include='object').columns
le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

df['AvgMonthlyCharges'] = df['TotalCharges'] / (df['tenure'] + 1)
df['ChargePerService'] = df['MonthlyCharges'] / (df['tenure'] + 1)

X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 2. Train best model ───────────────────────────────────────────
print("Training Logistic Regression...")
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train, y_train)

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)
auc = roc_auc_score(y_test, y_prob)
print(f"AUC-ROC: {auc:.4f}")

# ── 3. SHAP values ────────────────────────────────────────────────
print("Calculating SHAP values...")
explainer = shap.LinearExplainer(model, X_train)
shap_values = explainer.shap_values(X_test)

mean_shap = pd.DataFrame({
    'feature': X_test.columns,
    'importance': np.abs(shap_values).mean(axis=0)
}).sort_values('importance', ascending=False).head(10)

# ── 4. Build Dashboard ────────────────────────────────────────────
print("Building dashboard...")

# Churn risk categories
risk_df = pd.DataFrame({
    'churn_probability': y_prob,
    'actual': y_test.values,
    'predicted': y_pred
})
risk_df['risk_category'] = pd.cut(
    risk_df['churn_probability'],
    bins=[0, 0.3, 0.6, 1.0],
    labels=['Low Risk', 'Medium Risk', 'High Risk']
)

fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=[
        'Churn Distribution in Dataset',
        'Top 10 Features Driving Churn (SHAP)',
        'Customer Risk Distribution',
        'Churn Probability Distribution'
    ],
    specs=[
        [{"type": "xy"}, {"type": "xy"}],
        [{"type": "domain"}, {"type": "xy"}]
    ],
    vertical_spacing=0.15,
    horizontal_spacing=0.12
)

# Plot 1 — Churn distribution
churn_counts = y.value_counts()
fig.add_trace(
    go.Bar(
        x=['Stay', 'Churn'],
        y=[churn_counts[0], churn_counts[1]],
        marker_color=['#2ecc71', '#e74c3c'],
        text=[churn_counts[0], churn_counts[1]],
        textposition='outside',
        name='Customers'
    ),
    row=1, col=1
)

# Plot 2 — SHAP feature importance
fig.add_trace(
    go.Bar(
        x=mean_shap['importance'],
        y=mean_shap['feature'],
        orientation='h',
        marker_color='#3498db',
        name='SHAP Importance'
    ),
    row=1, col=2
)

# Plot 3 — Risk categories
risk_counts = risk_df['risk_category'].value_counts()
fig.add_trace(
    go.Pie(
        labels=risk_counts.index,
        values=risk_counts.values,
        marker_colors=['#2ecc71', '#f39c12', '#e74c3c'],
        hole=0.4,
        name='Risk'
    ),
    row=2, col=1
)

# Plot 4 — Probability distribution
fig.add_trace(
    go.Histogram(
        x=y_prob[y_test == 0],
        name='Actually Stayed',
        marker_color='#2ecc71',
        opacity=0.7,
        nbinsx=30
    ),
    row=2, col=2
)
fig.add_trace(
    go.Histogram(
        x=y_prob[y_test == 1],
        name='Actually Churned',
        marker_color='#e74c3c',
        opacity=0.7,
        nbinsx=30
    ),
    row=2, col=2
)

# Layout
fig.update_layout(
    title={
        'text': f'Customer Churn Prediction Dashboard — AUC-ROC: {auc:.4f}',
        'font': {'size': 20},
        'x': 0.5
    },
    height=800,
    showlegend=True,
    template='plotly_dark',
    paper_bgcolor='#1a1a2e',
    plot_bgcolor='#16213e',
    font=dict(color='white')
)

fig.update_xaxes(showgrid=True, gridcolor='#2d2d2d')
fig.update_yaxes(showgrid=True, gridcolor='#2d2d2d')

# Save dashboard
fig.write_html('churn_dashboard.html')
print("Dashboard saved: churn_dashboard.html")

# ── 5. High risk customers report ────────────────────────────────
print("\nGenerating high risk customer report...")

test_indices = X_test.index
original_df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
original_df['TotalCharges'] = pd.to_numeric(
    original_df['TotalCharges'], errors='coerce'
).fillna(0)

high_risk = pd.DataFrame({
    'CustomerID': original_df.loc[test_indices, 'customerID'].values,
    'Churn_Probability': y_prob,
    'Risk_Category': risk_df['risk_category'].values,
    'MonthlyCharges': original_df.loc[test_indices, 'MonthlyCharges'].values,
    'Tenure_Months': original_df.loc[test_indices, 'tenure'].values,
    'Contract': original_df.loc[test_indices, 'Contract'].values,
    'Actual_Churn': ['Yes' if x == 1 else 'No' for x in y_test.values]
}).sort_values('Churn_Probability', ascending=False)

high_risk.to_csv('high_risk_customers.csv', index=False)
print("High risk report saved: high_risk_customers.csv")
print(f"\nTop 10 highest risk customers:")
print(high_risk.head(10).to_string(index=False))
print("\nDone!")
