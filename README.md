# Telco Customer Churn — Analysis & Prediction

End-to-end data science project: exploratory analysis, model comparison, and an
interactive Streamlit dashboard to predict which customers are likely to churn.

## Dataset

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) —
7,043 customers, 21 raw attributes (demographics, account info, subscribed
services, billing). Churn rate is ~26.5%, so class imbalance is handled with
`class_weight="balanced"` / `scale_pos_weight` rather than oversampling.

## What's in here

```
churn-prediction/
├── data/                     # raw CSV
├── src/
│   ├── data_pipeline.py      # load, clean, feature-engineer
│   ├── train.py               # trains + compares 3 models, saves the best one
│   └── evaluate.py            # feature importance / coefficient analysis
├── models/                    # trained pipeline + metrics.json (generated)
├── reports/figures/           # ROC curves, confusion matrix, feature importance (generated)
├── app.py                     # Streamlit dashboard
└── requirements.txt
```

## Pipeline

1. **Cleaning** — `TotalCharges` is stored as a string with blanks for
   brand-new customers (`tenure == 0`); these are coerced and imputed to 0.
   Redundant categories (`"No internet service"` → `"No"`) are collapsed.
2. **Feature engineering** — tenure buckets, number of subscribed add-on
   services, month-to-month flag, and the gap between a customer's current
   monthly charge and their historical average spend (a proxy for recent
   price changes).
3. **Modeling** — logistic regression, random forest, and XGBoost, each
   inside a `ColumnTransformer` + `Pipeline`, evaluated with 5-fold
   stratified cross-validation and a held-out test set.
4. **Evaluation** — ROC-AUC as the primary metric (robust to the class
   imbalance), plus a full classification report, confusion matrix, and
   feature importance / coefficients for the winning model.

## Results

| Model | CV ROC-AUC | Test ROC-AUC | Accuracy | Churn recall |
|---|---|---|---|---|
| Logistic Regression | 0.847 ± 0.011 | **0.845** | 0.742 | 0.807 |
| Random Forest | 0.847 ± 0.010 | 0.844 | 0.767 | 0.773 |
| XGBoost | 0.842 ± 0.010 | 0.841 | 0.754 | 0.773 |

Logistic regression edges out the other two on test ROC-AUC and is the model
served by the app — a useful reminder that a well-regularized linear model
can match tree ensembles on a dataset this size, and it's the most
interpretable of the three.

**Top churn drivers** (logistic regression coefficients): fiber-optic
internet service and month-to-month contracts raise churn risk the most;
longer tenure and one/two-year contracts lower it the most. This lines up
with the standard story for this dataset — fiber customers tend to be
higher-price, lower-commitment subscribers.

## Running it

```bash
pip install -r requirements.txt
python src/train.py       # trains models, saves the best one to models/
python src/evaluate.py    # generates the feature-importance plot
streamlit run app.py      # launches the dashboard
```

## Possible extensions

- Hyperparameter tuning (grid/Bayesian search) for the XGBoost model
- SHAP values instead of raw coefficients, for per-customer explanations
- A cost-sensitive threshold (false negatives — missed churners — are
  usually more expensive than false positives for a retention team)
