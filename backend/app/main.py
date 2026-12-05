from datetime import datetime

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import Base, engine, get_db
from app.models.prediction import Prediction
from app.schemas import PredictionRecord, PredictionRequest, PredictionResponse
from app.services.inference import InferenceService
from app.services.dataset import DatasetService

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="SoilSense AI",
    description="Local machine-learning demonstration for soil condition classification.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

inference = InferenceService()
dataset = DatasetService()


@app.get("/api/health")
def health():
    return {"status": "ok", "models_loaded": True}


@app.get("/api/overview")
def overview(db: Session = Depends(get_db)):
    recent = db.scalars(select(Prediction).order_by(Prediction.created_at.desc()).limit(5)).all()
    metrics = dataset.metrics
    return {
        "dataset_records": metrics["record_count"],
        "soil_categories": len(metrics["class_distribution"]),
        "trained_algorithms": len(metrics["models"]),
        "best_model": metrics["best_model"],
        "selection_metric": metrics["selection_metric"],
        "class_distribution": [
            {"name": name, "value": count}
            for name, count in metrics["class_distribution"].items()
        ],
        "model_summary": {
            name: {
                "accuracy": values["accuracy"],
                "macro_f1": values["f1_macro"],
                "cv_macro_f1": values["cv_macro_f1_mean"],
            }
            for name, values in metrics["models"].items()
        },
        "recent_predictions": [
            {
                "id": item.id,
                "predicted_class": item.predicted_class,
                "model_used": item.model_used,
                "confidence": item.confidence,
                "created_at": item.created_at,
            }
            for item in recent
        ],
        "disclaimer": "Predictions describe the dataset's soil-condition taxonomy, not laboratory soil analysis or USDA soil texture classification.",
    }


@app.get("/api/models")
def models():
    metrics = dataset.metrics
    return {
        "best_model": metrics["best_model"],
        "selection_metric": metrics["selection_metric"],
        "models": list(metrics["models"].keys()),
    }


@app.get("/api/models/metrics")
def model_metrics():
    return dataset.metrics["models"]


@app.get("/api/dataset/summary")
def dataset_summary():
    return dataset.summary()


@app.get("/api/dataset/preview")
def dataset_preview(page: int = Query(1, ge=1), page_size: int = Query(25, ge=1, le=100)):
    return dataset.preview(page, page_size)


@app.get("/api/dataset/distribution")
def dataset_distribution():
    return {
        "classes": [
            {"name": name, "value": count}
            for name, count in dataset.class_distribution.items()
        ],
        "missing": dataset.missing_values(),
    }


@app.post("/api/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest, db: Session = Depends(get_db)):
    result = inference.predict(request.model_dump())
    record = Prediction(
        predicted_class=result["predicted_class"],
        model_used=result["model_used"],
        confidence=result["confidence"],
        input_summary=request.model_dump(),
        probabilities=result["probabilities"],
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return PredictionResponse(
        id=record.id,
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        model_used=result["model_used"],
        probabilities=result["probabilities"],
        feature_contributions=result["feature_contributions"],
        input_summary=request.model_dump(),
        created_at=record.created_at,
        disclaimer="Model output is not laboratory-grade soil testing. Probability values are model scores, not calibrated certainty.",
    )


@app.get("/api/predictions")
def predictions(
    db: Session = Depends(get_db),
    soil_class: str | None = None,
    search: str | None = None,
):
    statement = select(Prediction).order_by(Prediction.created_at.desc())
    records = db.scalars(statement).all()
    if soil_class:
        records = [item for item in records if item.predicted_class == soil_class]
    if search:
        query = search.lower()
        records = [
            item
            for item in records
            if query in item.predicted_class.lower()
            or query in item.model_used.lower()
            or query in str(item.input_summary).lower()
        ]
    return [
        PredictionRecord(
            id=item.id,
            predicted_class=item.predicted_class,
            model_used=item.model_used,
            confidence=item.confidence,
            input_summary=item.input_summary,
            probabilities=item.probabilities,
            created_at=item.created_at,
        )
        for item in records
    ]


@app.get("/api/predictions/{prediction_id}")
def prediction_detail(prediction_id: int, db: Session = Depends(get_db)):
    item = db.get(Prediction, prediction_id)
    if not item:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return PredictionRecord(
        id=item.id,
        predicted_class=item.predicted_class,
        model_used=item.model_used,
        confidence=item.confidence,
        input_summary=item.input_summary,
        probabilities=item.probabilities,
        created_at=item.created_at,
    )


@app.delete("/api/predictions/{prediction_id}", status_code=204)
def delete_prediction(prediction_id: int, db: Session = Depends(get_db)):
    item = db.get(Prediction, prediction_id)
    if not item:
        raise HTTPException(status_code=404, detail="Prediction not found")
    db.delete(item)
    db.commit()
