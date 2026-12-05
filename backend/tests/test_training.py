import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_dataset_quality_and_artifacts():
    frame = pd.read_excel(ROOT / "ml" / "data" / "Soil_Dataset.xlsx")
    assert len(frame) == 10429
    assert frame.duplicated().sum() == 0
    assert frame.isna().sum().sum() == 0

    metrics = json.loads((ROOT / "ml" / "artifacts" / "metrics.json").read_text())
    assert len(metrics["models"]) == 5
    assert metrics["best_model"] in metrics["models"]
