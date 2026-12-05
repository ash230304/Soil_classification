# SoilSense AI

SoilSense AI is an end-to-end academic machine-learning project that compares five classifiers for the `Soil_Condition` label in a 10,429-record soil sensor workbook.

## Dataset and target

The dataset contains temperature, humidity, electrical conductivity, pH, nitrogen, phosphorus, potassium, and several derived/label columns. Supported prediction features are:

- Temperature (`℃`)
- Humidity (`%`)
- Conductivity (`µS/cm`)
- pH
- Nitrogen (`mg/kg`)
- Phosphorus (`mg/kg`)
- Potassium (`mg/kg`)

The target is `Soil_Condition`: Excellent, Good, Moderate, Poor, and Marginal.

This is a soil-condition classification dataset, not a USDA soil texture or laboratory taxonomic soil dataset. The workbook source URL and sampling methodology are not documented, so geographic generalization is not claimed.

## Run locally

```bash
cd /Users/apple/soil_classification
source .venv/bin/activate
python -m pip install -r backend/requirements.txt

cd backend
python ml/training/train_models.py
uvicorn app.main:app --reload
```

In another terminal:

```bash
cd /Users/apple/soil_classification/frontend
npm install
npm run dev
```

Open `http://localhost:5173`. API documentation is at `http://localhost:8000/docs`.

## Validation

```bash
cd backend
pytest

cd ../frontend
npm test
npm run build
```

## Model selection

The training script uses an 80/20 stratified split and 3-fold stratified cross-validation. The best model is selected by mean cross-validated macro F1 before the held-out test set is evaluated. All preprocessing is inside scikit-learn pipelines.
