"""Train one logistic regression model per checkpoint and save results.

Run:  python src/train.py
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import cross_val_score,  train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (DATA_FILE, MODEL_DIR, PASS_MARK, RANDOM_STATE, REPORT_DIR, STAGES)


def load_data():
    df = pd.read_csv(DATA_FILE, sep=";")
    df["at_risk"] = (df["G3"] < PASS_MARK).astype(int)
    return df


def build_pipeline(X):
    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([
        ("prep", prep),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    df = load_data()
    print(f"Rows: {len(df)} | at-risk share: {df['at_risk'].mean():.1%}")

    all_metrics = {}
    for stage, cfg in STAGES.items():
        X = df.drop(columns=cfg["drop"] + ["at_risk"])
        y = df["at_risk"]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

        model = build_pipeline(X)
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)

        report = classification_report(y_te, pred, output_dict=True, zero_division=0)
        cv_recall = cross_val_score(model, X, y, cv=5, scoring="recall").mean()
        cv_auc = cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean()
        all_metrics[stage] = {
            "name": cfg["name"],
            "n_features": X.shape[1],
            "accuracy": report["accuracy"],
            "precision_at_risk": report["1"]["precision"],
            "recall_at_risk": report["1"]["recall"],
            "f1_at_risk": report["1"]["f1-score"],
            "roc_auc": roc_auc_score(y_te, proba),
            "cv_recall_mean": cv_recall,
            "cv_auc_mean": cv_auc,
        }
        print(f"\n=== {cfg['name']} ===")
        print(classification_report(y_te, pred, zero_division=0))
        print(f"ROC-AUC {all_metrics[stage]['roc_auc']:.3f} | "
              f"5-fold recall {cv_recall:.3f}")

        # Save model + the list of columns it expects
        joblib.dump({"model": model, "columns": X.columns.tolist()},
                    MODEL_DIR / f"stage{stage}.joblib")

        # Odds ratios (exp of coefficients)
        names = model.named_steps["prep"].get_feature_names_out()
        coefs = model.named_steps["clf"].coef_[0]
        odds = pd.DataFrame({"feature": names, "coef": coefs,
                             "odds_ratio": np.exp(coefs)}) \
                 .sort_values("coef", ascending=False)
        odds.to_csv(REPORT_DIR / f"odds_ratios_stage{stage}.csv", index=False)

        # Figures for the report
        fig, ax = plt.subplots(figsize=(4, 4))
        ConfusionMatrixDisplay(confusion_matrix(y_te, pred),
                               display_labels=["Not at-risk", "At-risk"]).plot(ax=ax)
        ax.set_title(f"Confusion matrix - stage {stage}")
        fig.tight_layout(); fig.savefig(REPORT_DIR / f"confusion_stage{stage}.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(4.5, 4))
        RocCurveDisplay.from_predictions(y_te, proba, ax=ax)
        ax.set_title(f"ROC curve - stage {stage}")
        fig.tight_layout(); fig.savefig(REPORT_DIR / f"roc_stage{stage}.png", dpi=200)
        plt.close(fig)

    with open(REPORT_DIR / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    print("\nSaved models to /models and results to /reports")


if __name__ == "__main__":
    main()
