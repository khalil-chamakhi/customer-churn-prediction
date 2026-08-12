"""
evaluate.py — inspect the saved model: top feature importances / coefficients,
and a human-readable summary of what actually drives churn in this dataset.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_pipeline import build_dataset, get_train_test_split

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
FIGURES_DIR = Path(__file__).resolve().parent.parent / "reports" / "figures"


def get_feature_names(preprocessor) -> list:
    num_cols = preprocessor.transformers_[0][2]
    cat_encoder = preprocessor.transformers_[1][1]
    cat_cols = preprocessor.transformers_[1][2]
    cat_names = cat_encoder.get_feature_names_out(cat_cols).tolist()
    return list(num_cols) + cat_names


def main():
    pipe = joblib.load(MODELS_DIR / "churn_model.joblib")
    preprocessor = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]
    feature_names = get_feature_names(preprocessor)

    if hasattr(model, "coef_"):
        importances = model.coef_[0]
    elif hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        raise ValueError("Model has neither coef_ nor feature_importances_")

    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .assign(abs_importance=lambda d: d["importance"].abs())
        .sort_values("abs_importance", ascending=False)
        .head(15)
    )

    print(importance_df[["feature", "importance"]].to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 6))
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in importance_df["importance"][::-1]]
    ax.barh(importance_df["feature"][::-1], importance_df["importance"][::-1], color=colors)
    ax.set_xlabel("Coefficient / importance (red = raises churn risk)")
    ax.set_title("Top 15 churn drivers")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved plot to {FIGURES_DIR / 'feature_importance.png'}")


if __name__ == "__main__":
    main()
