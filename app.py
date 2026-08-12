"""
app.py — Streamlit dashboard for the Telco churn project.

Run with:  streamlit run app.py
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent / "src"))
from data_pipeline import build_dataset, load_raw, clean, engineer_features, TARGET 

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

st.set_page_config(page_title="Telco Customer Churn", layout="wide")

sns.set_theme(style="whitegrid")


@st.cache_data
def load_data():
    return build_dataset()

@st.cache_data
def load_raw_data():
  
    return clean(load_raw())


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df = load_data()
df_raw = load_raw_data()
model = load_model()

st.title("Telco Customer Churn — Analysis & Prediction")

tab_overview, tab_eda, tab_predict, tab_model = st.tabs(
    ["Overview", "Exploratory Analysis", "Predict a Customer", "Model Performance"]
)

# ----------------------------------------------------------------- Overview
with tab_overview:
    col1, col2, col3, col4 = st.columns(4)
    churn_rate = df[TARGET].mean()
    col1.metric("Customers", f"{len(df):,}")
    col2.metric("Churn rate", f"{churn_rate:.1%}")
    col3.metric("Avg. monthly charge", f"${df['MonthlyCharges'].mean():.2f}")
    col4.metric("Avg. tenure", f"{df['tenure'].mean():.1f} mo")

    st.markdown(
        """
        This project predicts which customers are likely to churn using the
        [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)
        dataset (7,043 customers, 21 raw attributes). It compares three
        classifiers (logistic regression, random forest, XGBoost) under
        5-fold cross-validation and serves the best one here.
        """
    )
    st.dataframe(df.drop(columns=["customerID"]).head(20), use_container_width=True)

# ----------------------------------------------------------------- Exploratory Data Analysis
with tab_eda:
    st.subheader("What drives churn?")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(4, 3.5))
        df[TARGET].map({0: "No", 1: "Yes"}).value_counts().plot.bar(
            ax=ax, color=["#1f77b4", "#d62728"]
        )
        ax.set_title("Churn class distribution")
        ax.set_xlabel("")
        st.pyplot(fig)

    with c2:
        fig, ax = plt.subplots(figsize=(4, 3.5))
        sns.boxplot(data=df, x=TARGET, y="tenure", ax=ax)
        ax.set_xticklabels(["No churn", "Churn"])
        ax.set_title("Tenure vs. churn")
        st.pyplot(fig)

    c3, c4 = st.columns(2)
    with c3:
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        rate_by_contract = df.groupby("Contract")[TARGET].mean().sort_values()
        rate_by_contract.plot.barh(ax=ax, color="#ff7f0e")
        ax.set_title("Churn rate by contract type")
        ax.set_xlabel("Churn rate")
        st.pyplot(fig)

    with c4:
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        rate_by_internet = df.groupby("InternetService")[TARGET].mean().sort_values()
        rate_by_internet.plot.barh(ax=ax, color="#2ca02c")
        ax.set_title("Churn rate by internet service")
        ax.set_xlabel("Churn rate")
        st.pyplot(fig)

    st.subheader("Correlation heatmap (numeric features)")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df[numeric_cols].corr(), cmap="coolwarm", center=0, ax=ax, annot=False)
    st.pyplot(fig)









# ----------------------------------------------------------------- Predict
with tab_predict:
    st.subheader("Score a hypothetical customer")
    st.caption("Fill in the customer's profile and get a churn-risk prediction from the trained model.")

    input_cols = df_raw.drop(columns=["customerID", TARGET]).columns
    user_input = {}

    c1, c2, c3 = st.columns(3)
    columns_cycle = [c1, c2, c3]

    for i, col in enumerate(input_cols):
        target_col = columns_cycle[i % 3]
        series = df_raw[col]
        with target_col:
            if pd.api.types.is_numeric_dtype(series):
                lo, hi = float(series.min()), float(series.max())
                default = float(series.median())
                user_input[col] = st.slider(col, lo, hi, default, key=col)
            else:
                options = sorted(series.dropna().unique().tolist())
                user_input[col] = st.selectbox(col, options, key=col)


    if st.button("Predict churn risk", type="primary"):
        raw_input_df = pd.DataFrame([user_input])
        engineered_input_df = engineer_features(raw_input_df)
        proba = model.predict_proba(engineered_input_df)[0, 1]

        st.metric("Predicted churn probability", f"{proba:.1%}")
        if proba > 0.5:
            st.error("High risk — this customer profile is likely to churn.")
        else:
            st.success("Low risk — this customer profile is likely to stay.")
        with st.expander("See the derived features used for this prediction"):
            derived_cols = ["tenure_bucket", "avg_monthly_spend", "charge_delta","n_addon_services", "has_internet", "is_month_to_month"]
            st.dataframe(engineered_input_df[derived_cols], use_container_width=True)





# ----------------------------------------------------------------- Model
with tab_model:
    st.subheader("Model comparison & performance")
    fig_dir = ROOT / "reports" / "figures"

    c1, c2 = st.columns(2)
    with c1:
        roc_path = fig_dir / "roc_curves.png"
        if roc_path.exists():
            st.image(str(roc_path), caption="ROC curves (test set)")
    with c2:
        cm_path = fig_dir / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), caption="Confusion matrix — best model")

    fi_path = fig_dir / "feature_importance.png"
    if fi_path.exists():
        st.image(str(fi_path), caption="Top churn drivers")

    st.caption(
        "Run `python src/train.py` then `python src/evaluate.py` to regenerate "
        "these figures after changing the pipeline or model."
    )
