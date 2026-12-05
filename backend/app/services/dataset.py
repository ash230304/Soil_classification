from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "ml" / "data" / "Soil_Dataset.xlsx"
METRICS_PATH = ROOT / "ml" / "artifacts" / "metrics.json"
FEATURES = [
    "Temperature (℃)",
    "humidity(%)",
    "conductivity(us/cm)",
    "PH",
    "N(mg/kg)",
    "P(mg/kg)",
    "K(mg/kg)",
]


class DatasetService:
    def __init__(self) -> None:
        self.frame = pd.read_excel(DATA_PATH)
        self.metrics = json.loads(METRICS_PATH.read_text())
        self.class_distribution = self.frame["Soil_Condition"].value_counts().sort_index().to_dict()

    def summary(self) -> dict:
        numeric = self.frame[FEATURES].describe().to_dict()
        return {
            "record_count": len(self.frame),
            "feature_count": len(FEATURES),
            "features": FEATURES,
            "target": "Soil_Condition",
            "target_categories": sorted(self.frame["Soil_Condition"].unique().tolist()),
            "missing": self.missing_values(),
            "duplicates": int(self.frame.duplicated().sum()),
            "statistics": numeric,
            "correlation": self.frame[FEATURES].corr().round(4).fillna(0).to_dict(),
            "class_distribution": [
                {"name": name, "value": count}
                for name, count in self.class_distribution.items()
            ],
            "limitations": [
                "Source URL and dataset license are not included with the workbook.",
                "Sampling geography and methodology are not documented.",
                "The target is a soil-condition label, not a soil taxonomy or USDA texture class.",
                "Derived SQI and pH-class columns are excluded to reduce leakage.",
            ],
        }

    def preview(self, page: int, page_size: int) -> dict:
        start = (page - 1) * page_size
        subset = self.frame[FEATURES + ["Soil_Condition"]].iloc[start:start + page_size]
        return {
            "page": page,
            "page_size": page_size,
            "total": len(self.frame),
            "columns": FEATURES + ["Soil_Condition"],
            "rows": subset.where(pd.notna(subset), None).to_dict(orient="records"),
        }

    def missing_values(self) -> list[dict]:
        counts = self.frame.isna().sum()
        return [
            {"feature": str(column), "count": int(count)}
            for column, count in counts.items()
        ]
