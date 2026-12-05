from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd


ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "ml" / "artifacts"
FEATURE_NAMES = [
    "Temperature (℃)",
    "humidity(%)",
    "conductivity(us/cm)",
    "PH",
    "N(mg/kg)",
    "P(mg/kg)",
    "K(mg/kg)",
]


class InferenceService:
    def __init__(self) -> None:
        self.model = joblib.load(ARTIFACT_DIR / "best_model.joblib")
        self.metrics = json.loads((ARTIFACT_DIR / "metrics.json").read_text())
        self.feature_medians = self._load_feature_medians()

    def _load_feature_medians(self) -> dict[str, float]:
        dataset = Path(__file__).resolve().parents[2] / "ml" / "data" / "Soil_Dataset.xlsx"
        frame = pd.read_excel(dataset)
        return {name: float(frame[name].median()) for name in FEATURE_NAMES}

    def predict(self, values: dict) -> dict:
        row = {
            "Temperature (℃)": values["temperature"],
            "humidity(%)": values["humidity"],
            "conductivity(us/cm)": values["conductivity"],
            "PH": values["ph"],
            "N(mg/kg)": values["nitrogen"],
            "P(mg/kg)": values["phosphorus"],
            "K(mg/kg)": values["potassium"],
        }
        frame = pd.DataFrame([row], columns=FEATURE_NAMES)
        predicted = str(self.model.predict(frame)[0])

        if hasattr(self.model, "predict_proba"):
            raw = self.model.predict_proba(frame)[0]
            classes = [str(value) for value in self.model.classes_]
            probabilities = {name: float(score) for name, score in zip(classes, raw)}
        else:
            probabilities = {predicted: 1.0}

        confidence = probabilities[predicted]

        estimator = self.model.named_steps["model"]
        if hasattr(estimator, "feature_importances_"):
            importances = estimator.feature_importances_
            contributions = [
                {
                    "feature": name,
                    "importance": float(value),
                    "input_value": float(row[name]),
                    "dataset_median": self.feature_medians[name],
                }
                for name, value in sorted(
                    zip(FEATURE_NAMES, importances),
                    key=lambda item: item[1],
                    reverse=True,
                )
            ]
        else:
            contributions = [
                {"feature": name, "importance": 0.0, "input_value": float(row[name]), "dataset_median": self.feature_medians[name]}
                for name in FEATURE_NAMES
            ]

        return {
            "predicted_class": predicted,
            "confidence": float(confidence),
            "probabilities": probabilities,
            "feature_contributions": contributions,
            "model_used": self.metrics["best_model"],
        }
