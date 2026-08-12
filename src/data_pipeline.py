"""
data_pipeline.py — load, clean, and feature-engineer the Telco Customer Churn dataset.

Dataset: IBM Telco Customer Churn (7,043 customers, 21 columns).
Source: https://github.com/IBM/telco-customer-churn-on-icp4d
"""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "Telco-Customer-Churn.csv"

TARGET = "Churn"
ID_COL = "customerID"


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # TotalCharges is read as object because a handful of rows (new customers,
    # tenure == 0) have blank strings instead of numbers. Coerce and impute.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing = df["TotalCharges"].isna().sum()
    if n_missing:
        # tenure == 0 customers haven't been billed yet -> TotalCharges == 0
        df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
        df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Normalize "No internet service" / "No phone service" to "No" — they are
    # functionally the same category and needlessly inflate cardinality.
    service_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    for col in service_cols:
        df[col] = df[col].replace({"No internet service": "No"})
    df["MultipleLines"] = df["MultipleLines"].replace({"No phone service": "No"})

    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Tenure buckets — churn risk is highly non-linear in tenure (new
    # customers churn far more than long-tenured ones), so binning helps
    # linear models and makes the EDA story clearer.
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6mo", "6-12mo", "1-2yr", "2-4yr", "4-6yr"],
    )

    # Average monthly spend implied by total charges vs. actual monthly
    # charge — a growing gap can indicate a recent price change or promo
    # rolling off, both plausible churn triggers.
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)
    df["charge_delta"] = df["MonthlyCharges"] - df["avg_monthly_spend"]

    # Count of subscribed add-on services — more add-ons = more switching
    # cost = plausible retention signal.
    addon_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["n_addon_services"] = (df[addon_cols] == "Yes").sum(axis=1)

    df["has_internet"] = (df["InternetService"] != "No").astype(int)
    df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)

    return df


def build_dataset(path: Path = RAW_PATH) -> pd.DataFrame:
    return engineer_features(clean(load_raw(path)))


def get_train_test_split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    y = df[TARGET]
    X = df.drop(columns=[TARGET, ID_COL])
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


if __name__ == "__main__":
    data = build_dataset()
    print(data.shape)
    print(data[TARGET].value_counts(normalize=True))
    print(data.dtypes)
