import argparse
import json
import yaml
import joblib
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
    ConfusionMatrixDisplay,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# NOTE: Use imblearn Pipeline so we can place SMOTE *after* preprocessing
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE


# ----------------------------- utils -----------------------------
def load_config(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_preprocessor_and_models(random_state: int):
    """
    Returns:
      preprocessor: ColumnTransformer (impute -> scale/onehot)
      models: dict[str, estimator]
      numeric_features, categorical_features: lists used for schema
    """
    # ---- features (include engineered ones) ----
    numeric_features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "SeniorCitizen",
        "charges_per_tenure",
        "is_long_contract",
    ]
    categorical_features = [
        "gender",
        "Partner",
        "Dependents",
        "Contract",
        "InternetService",
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "TechSupport",
        "PaperlessBilling",
        "PaymentMethod",
        "tenure_group",
    ]

    # ---- preprocessing ----
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_features),
            ("cat", cat_pipe, categorical_features),
        ]
    )

    # ---- candidate models ----
    models = {
        # liblinear is stable for binary LR; class_weight helps imbalance
        "logistic_regression": LogisticRegression(
            solver="liblinear", max_iter=1000, class_weight="balanced"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=random_state,
            class_weight="balanced_subsample",
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="auc",
            random_state=random_state,
            tree_method="hist",
        ),
    }

    return preprocessor, models, numeric_features, categorical_features


# ----------------------------- main -----------------------------
def main(cfg_path: str):
    cfg = load_config(cfg_path)

    data_path = Path(cfg["data"]["raw_csv"])
    target = cfg["data"]["target"]
    test_size = cfg["data"]["test_size"]
    random_state = int(cfg["data"]["random_state"])

    # ---- load ----
    df = pd.read_csv(data_path)

    # ---- feature engineering (on raw df) ----
    if "tenure" in df.columns:
        df["tenure_group"] = pd.cut(
            df["tenure"],
            bins=[0, 12, 24, 48, 72],
            labels=["<1yr", "1-2yrs", "2-4yrs", "4-6yrs"],
        )

    if "TotalCharges" in df.columns and "tenure" in df.columns:
        df["charges_per_tenure"] = df["TotalCharges"] / (df["tenure"] + 1)

    if "Contract" in df.columns:
        df["is_long_contract"] = df["Contract"].apply(
            lambda x: 1 if "year" in str(x).lower() else 0
        )

    # make TotalCharges numeric safely
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # ---- target ----
    y_raw = df[target]
    if y_raw.dtype == object:
        y = (
            y_raw.astype(str)
            .str.strip()
            .str.lower()
            .map(
                {
                    "yes": 1,
                    "y": 1,
                    "true": 1,
                    "1": 1,
                    "no": 0,
                    "n": 0,
                    "false": 0,
                    "0": 0,
                }
            )
            .astype("Int64")
            .fillna(0)
            .astype(int)
        )
    else:
        y = y_raw.astype(int)

    X = df.drop(columns=[target])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    preprocessor, models, num_cols, cat_cols = build_preprocessor_and_models(
        random_state
    )

    # ---- train/evaluate candidates (SMOTE in-pipeline) ----
    best_name, best_auc, best_pipeline = None, -1.0, None
    metrics = {}

    for name, mdl in models.items():
        # SMOTE runs on the *transformed* (numeric one-hot) features
        pipe = ImbPipeline(
            steps=[
                ("prep", preprocessor),
                ("balance", SMOTE(random_state=random_state)),
                ("clf", mdl),
            ]
        )

        pipe.fit(X_train, y_train)

        proba = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        preds = (proba >= 0.5).astype(int)
        cm = confusion_matrix(y_test, preds).tolist()
        report = classification_report(y_test, preds, output_dict=True)

        metrics[name] = {
            "roc_auc": float(auc),
            "confusion_matrix": cm,
            "report": report,
        }

        if auc > best_auc:
            best_auc, best_name, best_pipeline = auc, name, pipe

    # ---- save artifacts ----
    Path("artifacts").mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, cfg["artifacts"]["model_path"])

    with open(cfg["artifacts"]["metrics_path"], "w") as f:
        json.dump({"best_model": best_name, **metrics}, f, indent=2)

    feature_schema = {
        "numeric": num_cols,
        "categorical": cat_cols,
        "all_features": num_cols + cat_cols,
    }
    with open(cfg["artifacts"]["schema_path"], "w") as f:
        json.dump(feature_schema, f, indent=2)

    print(f"Best model: {best_name} | ROC-AUC: {best_auc:.4f}")
    print(f"Saved model to {cfg['artifacts']['model_path']}")
    print(f"Metrics saved to {cfg['artifacts']['metrics_path']}")

    # ---- plots ----
    Path("reports").mkdir(parents=True, exist_ok=True)
    y_proba = best_pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    plt.figure()
    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.title("ROC Curve")
    plt.savefig("reports/roc_curve.png", bbox_inches="tight")
    plt.close()

    plt.figure()
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Confusion Matrix")
    plt.savefig("reports/confusion_matrix.png", bbox_inches="tight")
    plt.close()

    # also copy metrics to reports for convenience
    try:
        import shutil

        shutil.copy(cfg["artifacts"]["metrics_path"], "reports/metrics.json")
    except Exception:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)
