# Customer Churn Prediction & Interactive Dashboard

An end-to-end machine learning system to predict customer churn for a 
telecom company, with an interactive Plotly dashboard and SHAP explainability.

## Business Problem

Customer churn costs telecoms millions annually. Acquiring a new customer 
costs 5x more than retaining an existing one. This system identifies 
which customers are at high risk of leaving — before they leave — so 
the business can intervene proactively.

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
— 7,043 customers with 20 features including contract type, monthly 
charges, tenure, and service subscriptions.

## Approach

1. **Data Cleaning** — Fixed TotalCharges column stored as string with 
   whitespace entries for new customers
2. **Feature Engineering** — Created AvgMonthlyCharges and ChargePerService 
   ratio features
3. **Encoding** — Label encoded 15 categorical features
4. **Model Comparison** — Trained Logistic Regression, Random Forest, 
   and XGBoost
5. **SHAP Analysis** — Identified key drivers of churn
6. **Interactive Dashboard** — Built with Plotly showing risk distribution, 
   feature importance, and probability distributions
7. **Risk Reporting** — Generated actionable high-risk customer report

## Results

| Model | AUC-ROC |
|---|---|
| Logistic Regression | **0.8465** |
| XGBoost | 0.8215 |
| Random Forest | 0.8168 |

Logistic Regression outperformed more complex models — indicating that 
churn in this dataset has relatively linear relationships with features. 
Model selection was driven by evidence, not assumptions.

## Key Insights

- **Tenure is the strongest predictor** — longer-tenured customers churn 
  far less
- **Contract type is second** — month-to-month customers churn at much 
  higher rates than annual contract customers
- **High-risk profile** — new customers (1 month tenure) on month-to-month 
  contracts with high monthly charges have 95%+ churn probability
- **13.4% of customers are high risk** — actionable target for retention 
  campaigns

## Dashboard Preview

![Dashboard](dashboard_preview.png)

## SHAP Feature Importance

![SHAP Bar](shap_bar.png)
![SHAP Summary](shap_summary.png)

## Tech Stack

- Python 3
- pandas, numpy
- scikit-learn
- XGBoost
- SHAP
- Plotly (interactive dashboard)
- matplotlib, seaborn

## How to Run

```bash
git clone https://github.com/nithinss16/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt

# Download dataset from Kaggle and place CSV in folder
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn

python3 explore.py       # Data exploration
python3 train.py         # Model training and comparison  
python3 shap_plots.py    # SHAP analysis
python3 dashboard.py     # Generate interactive dashboard
open churn_dashboard.html # View dashboard
```

## Files

- `explore.py` — Data exploration and quality checks
- `train.py` — Model training, comparison, and evaluation
- `shap_plots.py` — SHAP explainability visualisations
- `dashboard.py` — Interactive Plotly dashboard generation
- `churn_dashboard.html` — Interactive dashboard (open in browser)
- `shap_bar.png` / `shap_summary.png` — SHAP visualisations