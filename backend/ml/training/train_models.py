from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "Soil_Dataset.xlsx"
ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"
FEATURES = [
    "Temperature (℃)",
    "humidity(%)",
    "conductivity(us/cm)",
    "PH",
    "N(mg/kg)",
    "P(mg/kg)",
    "K(mg/kg)",
]
TARGET = "Soil_Condition"


def build_pipeline(model, scale: bool) -> Pipeline:
    steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def main() -> None:
    df = pd.read_excel(DATA_PATH)
    missing_features = [column for column in FEATURES + [TARGET] if column not in df.columns]
    if missing_features:
        raise RuntimeError(f"Missing required columns: {missing_features}")

    X = df[FEATURES]
    y = df[TARGET].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    classifiers = {
        "SVM": build_pipeline(
            SVC(probability=True, class_weight="balanced", random_state=42),
            scale=True,
        ),
        "Random Forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            scale=False,
        ),
        "KNN": build_pipeline(
            KNeighborsClassifier(n_neighbors=7),
            scale=True,
        ),
        "Decision Tree": build_pipeline(
            DecisionTreeClassifier(
                class_weight="balanced",
                random_state=42,
                max_depth=12,
            ),
            scale=False,
        ),
        "Gaussian Naive Bayes": build_pipeline(GaussianNB(), scale=False),
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    metrics: dict[str, dict] = {}
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    for name, pipeline in classifiers.items():
        started = time.perf_counter()
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
            n_jobs=-1,
        )
        training_started = time.perf_counter()
        pipeline.fit(X_train, y_train)
        training_seconds = time.perf_counter() - training_started
        prediction_started = time.perf_counter()
        predictions = pipeline.predict(X_test)
        prediction_seconds = time.perf_counter() - prediction_started

        labels = sorted(y.unique())
        report = classification_report(
            y_test, predictions, labels=labels, output_dict=True, zero_division=0
        )
        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
            "precision_weighted": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
            "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
            "cv_macro_f1_mean": float(cv_scores["test_macro_f1"].mean()),
            "cv_macro_f1_std": float(cv_scores["test_macro_f1"].std()),
            "cv_accuracy_mean": float(cv_scores["test_accuracy"].mean()),
            "training_seconds": training_seconds,
            "prediction_seconds": prediction_seconds,
            "elapsed_seconds": time.perf_counter() - started,
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
            "labels": labels,
            "classification_report": report,
        }
        joblib.dump(pipeline, ARTIFACT_DIR / f"{name.lower().replace(' ', '_')}.joblib")

    best_name = max(metrics, key=lambda name: metrics[name]["cv_macro_f1_mean"])
    joblib.dump(classifiers[best_name], ARTIFACT_DIR / "best_model.joblib")
    joblib.dump(FEATURES, ARTIFACT_DIR / "features.joblib")

    output = {
        "dataset": str(DATA_PATH),
        "target": TARGET,
        "taxonomy": "soil condition label",
        "features": FEATURES,
        "record_count": len(df),
        "test_size": len(X_test),
        "train_size": len(X_train),
        "random_state": 42,
        "selection_metric": "cross-validated macro F1",
        "best_model": best_name,
        "class_distribution": y.value_counts().sort_index().to_dict(),
        "models": metrics,
    }
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(output, indent=2))
    print(json.dumps({"best_model": best_name, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
