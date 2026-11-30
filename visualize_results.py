"""Generate presentation-ready result charts from saved model outputs.

Produces three PNGs in outputs/:
  results_roc_auc_comparison.png  — grouped bar chart, all models with/without sentiment
  results_roc_curves.png          — ROC curves, all three models without sentiment
  results_feature_importance.png  — XGBoost top-20 feature importance
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc

ROOT_DIR = Path(__file__).resolve().parent
OUTPUTS = ROOT_DIR / "outputs"
MODEL_READY = ROOT_DIR / "data" / "processed" / "model_ready"


def load_outputs():
    rf  = json.loads((OUTPUTS / "random_forest_sentiment_comparison.json").read_text())
    xgb = json.loads((OUTPUTS / "xgboost_sentiment_comparison.json").read_text())
    lr_df = pd.read_csv(OUTPUTS / "baseline_model" / "baseline_model_results.csv")

    lr = {}
    for _, row in lr_df.iterrows():
        key = "with_sentiment" if "With Sentiment" in row["Model"] else "without_sentiment"
        lr[key] = {"roc_auc": row["ROC-AUC"]}

    return lr, rf, xgb


def plot_roc_auc_comparison(lr, rf, xgb):
    models = ["Logistic\nRegression", "Random\nForest", "XGBoost"]
    without = [
        lr["without_sentiment"]["roc_auc"],
        rf["models"]["without_sentiment"]["roc_auc"],
        xgb["models"]["without_sentiment"]["roc_auc"],
    ]
    with_sent = [
        lr.get("with_sentiment", {}).get("roc_auc", None),
        rf["models"]["with_sentiment"]["roc_auc"],
        xgb["models"]["with_sentiment"]["roc_auc"],
    ]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width / 2, without,  width, label="Without sentiment", color="#4c72b0")
    bars2 = ax.bar(x + width / 2, with_sent, width, label="With sentiment",    color="#55a868")

    for bar in bars1 + bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("ROC-AUC")
    ax.set_title("Model Performance: With vs Without Sentiment")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0.5, 0.95)
    ax.legend()
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    path = OUTPUTS / "results_roc_auc_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path.name}")


def plot_roc_curves(rf, xgb):
    y_true = np.array(rf["test_labels"])

    # Load LR probabilities from pkl
    lr_pkl = OUTPUTS / "baseline_model" / "logistic_regression_without_sentiment.pkl"
    X_test = pd.read_csv(MODEL_READY / "X_test.csv")
    lr_data = joblib.load(lr_pkl)
    lr_model = lr_data["model"]
    lr_features = lr_data["features"]
    lr_probs = lr_model.predict_proba(X_test[lr_features])[:, 1]

    rf_probs  = np.array(rf["models"]["without_sentiment"]["success_probabilities"])
    xgb_probs = np.array(xgb["models"]["without_sentiment"]["success_probabilities"])

    fig, ax = plt.subplots(figsize=(7, 6))
    for label, probs, color in (
        ("Logistic Regression", lr_probs,  "#e377c2"),
        ("Random Forest",       rf_probs,  "#ff7f0e"),
        ("XGBoost",             xgb_probs, "#1f77b4"),
    ):
        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {roc_auc:.3f})", color=color, lw=2)

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Without Sentiment")
    ax.legend(loc="lower right")
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.xaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    fig.tight_layout()
    path = OUTPUTS / "results_roc_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path.name}")


def plot_feature_importance(xgb, top_n=20):
    pkl_path = OUTPUTS / "xgboost_without_sentiment.pkl"
    data = joblib.load(pkl_path)
    model    = data["model"]
    features = data["features"]

    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]
    names  = [features[i] for i in indices]
    values = importances[indices]

    # Shorten fingerprint column names for readability
    names = [f"fp_{n.split('_')[1]}" if n.startswith("fp_") else n for n in names]

    fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.38)))
    ax.barh(names, values, color="#4c72b0")
    ax.set_xlabel("Feature importance (gain)")
    ax.set_title(f"XGBoost — Top {top_n} Feature Importances (Without Sentiment)")
    fig.tight_layout()

    path = OUTPUTS / "results_feature_importance.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path.name}")


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    lr, rf, xgb = load_outputs()
    plot_roc_auc_comparison(lr, rf, xgb)
    plot_roc_curves(rf, xgb)
    plot_feature_importance(xgb)
    print("Done.")


if __name__ == "__main__":
    main()
