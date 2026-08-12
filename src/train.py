"""
train.py — build a preprocessing + model pipeline, compare three classifiers,
and save the best one.

Models compared:
  - Logistic Regression  (interpretable baseline)
  - Random Forest         (handles non-linear feature interactions)
  - XGBoost                (usually the strongest tabular baseline)

Class imbalance (~27% churn) is handled with class_weight="balanced" /
scale_pos_weight rather than SMOTE, since SMOTE on top of one-hot categorical
features tends to generate unrealistic synthetic customers.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    RocCurveDisplay,
)
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

from data_pipeline import build_dataset, get_train_test_split, TARGET

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
FIGURES_DIR = Path(__file__).resolve().parent.parent / "reports" / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def get_candidate_models(scale_pos_weight: float) -> dict:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced",
            random_state=42, n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss", random_state=42, n_jobs=-1,
        ),
    }


def main():
    df = build_dataset()
    X_train, X_test, y_train, y_test = get_train_test_split(df)

    preprocessor = build_preprocessor(X_train)
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    results = {}
    fitted_pipelines = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in get_candidate_models(scale_pos_weight).items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        preds = pipe.predict(X_test)
        test_auc = roc_auc_score(y_test, proba)

        results[name] = {
            "cv_roc_auc_mean": float(cv_scores.mean()),
            "cv_roc_auc_std": float(cv_scores.std()),
            "test_roc_auc": float(test_auc),
            "classification_report": classification_report(y_test, preds, output_dict=True),
        }
        fitted_pipelines[name] = pipe
        print(f"{name:20s}  CV ROC-AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}   "
              f"Test ROC-AUC: {test_auc:.3f}")

    best_name = max(results, key=lambda n: results[n]["test_roc_auc"])
    best_pipe = fitted_pipelines[best_name]
    print(f"\nBest model: {best_name} (test ROC-AUC = {results[best_name]['test_roc_auc']:.3f})")

    joblib.dump(best_pipe, MODELS_DIR / "churn_model.joblib")
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)

    # --- plots -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pipe in fitted_pipelines.items():
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_title("ROC curves — churn classifiers")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)

    cm = confusion_matrix(y_test, best_pipe.predict(X_test))
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No churn", "Churn"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No churn", "Churn"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix — {best_name}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    return results, best_name


if __name__ == "__main__":
    main()
