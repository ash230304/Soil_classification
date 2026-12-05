# SoilSense AI — Viva and Codebase Notes

This guide explains the current implementation in this repository. It is written to help you explain both what works and what still needs further validation. The project is an academic prototype, not a certified soil-testing product.

## 1. Short project introduction

> SoilSense AI is a local full-stack machine-learning application. It trains and compares five scikit-learn classifiers on a soil sensor workbook to predict the workbook's `Soil_Condition` label. A FastAPI service exposes inference, dataset and model information, and stores prediction history in SQLite. A React and TypeScript dashboard calls that API. The prediction is a data-driven estimate within this dataset's labels; it is not laboratory testing or a soil taxonomy determination.

## 2. What the dataset actually represents

The source workbook is `backend/ml/data/Soil_Dataset.xlsx`.

- It has one worksheet, 10,429 records, and 14 columns.
- The inspected workbook had no missing cells and no exact duplicate rows.
- The prediction target is `Soil_Condition`, with labels `Excellent`, `Good`, `Moderate`, `Poor`, and `Marginal`.
- The seven model inputs are:

| Input in API | Source workbook column | Unit as recorded |
|---|---|---|
| `temperature` | `Temperature (℃)` | °C |
| `humidity` | `humidity(%)` | % |
| `conductivity` | `conductivity(us/cm)` | µS/cm |
| `ph` | `PH` | pH |
| `nitrogen` | `N(mg/kg)` | mg/kg |
| `phosphorus` | `P(mg/kg)` | mg/kg |
| `potassium` | `K(mg/kg)` | mg/kg |

Humidity is the workbook's name; do not casually rename it to volumetric soil moisture. Sand, silt, clay, and organic matter are not in the workbook and are not prediction inputs.

The workbook does not establish a source URL, license, sampling geography, or collection methodology. The project therefore avoids claiming global coverage or external validation.

### Why several columns are excluded

- `SQI`, `SQI_Class`, and `Fertility(mg/kg)` can encode a quality score or a close proxy for the target. Including them risks target leakage and would make the model learn a shortcut unavailable in the intended user form.
- `PH_Class` is derived from pH, so it must not be used as a model input when pH is already provided.
- `Description` may identify a site/location and could encourage memorizing site patterns.
- `Time` can encode temporal collection patterns and is not part of the current sensor form.

The application predicts the workbook's *soil condition label*. It does not predict USDA texture, a soil taxonomy class, or agricultural suitability.

## 3. Architecture at a glance

```text
Excel workbook
    │
    ├── training script (pandas + scikit-learn)
    │       ├── per-model joblib files
    │       ├── best_model.joblib
    │       └── metrics.json
    │
    ├── FastAPI application
    │       ├── inference and dataset services
    │       ├── Pydantic request validation
    │       └── SQLAlchemy → SQLite prediction history
    │
    └── React + TypeScript frontend
            └── HTTP requests to /api/*
```

### Main folders and files

- `backend/ml/data/`: original workbook used by the local project.
- `backend/ml/training/train_models.py`: preprocessing pipelines, classifier training, validation metrics, model selection, and artifact writing.
- `backend/ml/artifacts/`: generated model files and metrics consumed by the API.
- `backend/app/main.py`: FastAPI application and REST endpoints.
- `backend/app/schemas.py`: Pydantic request/response validation shapes.
- `backend/app/services/inference.py`: converts API names to model feature names and performs inference.
- `backend/app/services/dataset.py`: loads dataset and reports its summary/preview.
- `backend/app/database.py`: SQLAlchemy engine, session factory, and dependency.
- `backend/app/models/prediction.py`: SQLite prediction-history table mapping.
- `backend/tests/`: API and dataset/artifact tests.
- `frontend/src/App.tsx`: routes, navigation, pages, charts, forms, and API calls.
- `frontend/src/styles.css`: responsive layout and visual design.
- `frontend/src/main.tsx`: React application entry point.

## 4. Machine-learning workflow

### Data split and preprocessing

1. The script loads the workbook with pandas.
2. It verifies that the expected feature and target columns exist.
3. It separates `X` (seven measurements) from `y` (`Soil_Condition`).
4. It makes a stratified 80/20 train/test split using `random_state=42`.
5. Each model is wrapped in a scikit-learn `Pipeline` with a median `SimpleImputer`. SVM and KNN also get `StandardScaler`; tree models and Gaussian Naive Bayes do not.
6. Cross-validation happens on the training partition only. The best algorithm is selected by mean 3-fold CV macro F1.
7. Each final pipeline is fitted on all training data and then scored once on the held-out test partition.

Putting imputation and scaling in the pipeline means each cross-validation fold fits preprocessing only on that fold's training portion, rather than learning its medians/scales from its validation fold.

There are no missing input cells in the current workbook, so the imputer does not change these existing rows. It is still useful as a pipeline guard if future input rows are incomplete, but the public API currently requires every input.

### Models compared

- **SVM:** finds a decision boundary; scaling is important because features have different numeric ranges.
- **Random Forest:** combines many decision trees; supports nonlinear splits and reduces the variance of a single tree. The implementation uses 200 trees.
- **KNN:** classifies using nearby training points; distance comparisons require scaling.
- **Decision Tree:** learns if/then feature thresholds; easy to interpret but can overfit. This implementation caps depth at 12.
- **Gaussian Naive Bayes:** probabilistic baseline based on a conditional-independence assumption between features within each class.

`class_weight="balanced"` is used for SVM, Random Forest, and Decision Tree to account for rare classes. KNN and Gaussian Naive Bayes do not currently use class weighting.

### Metrics — how to discuss them

- **Accuracy:** fraction of all samples classified correctly. It can hide weak minority-class performance.
- **Precision:** among items predicted as a class, fraction that truly belong to it.
- **Recall:** among actual items of a class, fraction found by the model.
- **F1:** harmonic balance of precision and recall.
- **Macro average:** calculate metric separately for each class, then give each class equal weight.
- **Weighted average:** average by number of actual examples per class, so common classes dominate more.
- **Confusion matrix:** rows are true classes and columns are predicted classes, in the recorded `labels` order.
- **Cross-validation:** repeated train/validation folds on the training data used to estimate selection performance.
- **Training/prediction time:** rough runtime measurements, dependent on machine and runtime environment.

The dataset is highly imbalanced: `Moderate` has 8,533 rows, while `Marginal` has 23 and `Poor` has 56. This is why macro F1 and per-class results matter more than accuracy alone.

### Current saved results

These are the values in `backend/ml/artifacts/metrics.json`; retraining may change them with package versions or code changes.

| Model | Test accuracy | Test macro F1 | 3-fold CV macro F1 |
|---|---:|---:|---:|
| SVM | 0.9578 | 0.8141 | 0.7497 |
| Random Forest | 1.0000 | 1.0000 | 0.9918 |
| KNN | 0.9698 | 0.7296 | 0.7540 |
| Decision Tree | 1.0000 | 1.0000 | 1.0000 |
| Gaussian Naive Bayes | 0.8102 | 0.6330 | 0.5900 |

Decision Tree was selected because its training-only cross-validation macro F1 is highest. The test score was calculated after selection; it is not the selection criterion.

**Important scientific caveat:** the perfect Decision Tree cross-validation and test metrics are unusually strong and should not be presented as proof of real-world soil measurement accuracy. The labels/features may have a simple deterministic relationship, and the workbook may contain repeated or closely related observations. The current random row split does not group records by site or time. Before making a strong generalization claim, investigate label-generation rules, repeated samples, collection groups, and evaluate on an independently collected dataset or a defensible group/time split.

The current script compares sensible baseline configurations but does **not** run GridSearchCV/RandomizedSearchCV. Do not claim that hyperparameter tuning was performed.

## 5. Backend and API walkthrough

FastAPI is used to expose documented JSON endpoints and validate data using Pydantic. SQLAlchemy separates database interactions from endpoint code, while SQLite keeps the prototype easy to run locally without a database server.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Basic app/model availability response |
| `GET /api/overview` | Counts, class balance, model summary, recent records |
| `GET /api/models` | Model names and selected model |
| `GET /api/models/metrics` | Per-model saved metrics |
| `GET /api/dataset/summary` | Feature summary, missing counts, correlations and limitations |
| `GET /api/dataset/preview?page=1&page_size=25` | Bounded data preview |
| `GET /api/dataset/distribution` | Target distribution and missing counts |
| `POST /api/predict` | Validate input, infer, and persist the result |
| `GET /api/predictions` | Read history; supports class/search query filters |
| `GET /api/predictions/{id}` | Read one stored result |
| `DELETE /api/predictions/{id}` | Delete one stored result |

`PredictionRequest` applies simple bounds, such as pH 0–14 and humidity 0–100. The analyzer additionally defaults to the min/max range seen in the dataset in its input controls. API validation bounds and the data's observed range are not identical: a physically allowed value outside training observations can still be extrapolation and should be treated cautiously.

`/docs` is generated by FastAPI and provides interactive API documentation.

## 6. Frontend walkthrough

The frontend is a Vite-built React/TypeScript application. React Router selects one of six pages without a full page reload. Recharts renders charts from API responses. Lucide React provides icons.

- **Overview:** dataset counts, model counts, best model, class distribution, recent prediction activity.
- **Soil Analyzer:** form for the seven supported measurements; sends JSON to `/api/predict`.
- **Model Comparison:** charts/tables populated from `/api/models/metrics`.
- **Dataset Explorer:** dataset summary and a small paginated preview.
- **Prediction History:** searches/filters saved records and can delete one.
- **About Project:** explains the target, methodology, algorithms, and limitations.

The browser currently calls `http://localhost:8000` directly. This is appropriate for local development; production deployment should configure the API base URL rather than hardcoding localhost.

## 7. Persistence, artifacts, and reproducibility

- Training outputs live in `backend/ml/artifacts/`.
- `best_model.joblib` is the model loaded for predictions.
- `metrics.json` is the source for model comparison and overview metrics.
- `soilsense.db` is a local SQLite database created at runtime and ignored by Git.
- The model artifact and metrics file must come from the same training run; regenerate them together using the training script.
- `random_state=42`, stratified splitting, fixed classifiers, and recorded metrics improve reproducibility. Exact metrics can still depend on dependency versions and environment.

Joblib artifacts use Python pickle mechanisms. Only load artifacts you created or otherwise trust; do not load untrusted `.joblib` files.

## 8. Run and verify locally

From the project directory:

```bash
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
cd backend
python ml/training/train_models.py
uvicorn app.main:app --reload
```

In another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`; API docs are at `http://localhost:8000/docs`.

Run tests and production build:

```bash
cd backend
pytest
cd ../frontend
npm test
npm run build
```

Example request:

```bash
curl -X POST http://localhost:8000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"temperature":31.5,"humidity":35,"conductivity":585,"ph":7.4,"nitrogen":83,"phosphorus":220,"potassium":213}'
```

## 9. Viva questions and concise answers

### Why did you choose this target?

The workbook explicitly contains `Soil_Condition` labels. The project predicts those dataset labels and does not invent a soil texture/taxonomy target that the workbook does not provide.

### Why remove SQI and PH_Class?

They are derived or closely related to labels/inputs. Keeping them could leak target information and make offline metrics look better than a real inference scenario where those columns are not supplied.

### Why stratify the split?

It preserves approximately the same target class proportions in train and test. That matters because the target classes are very uneven.

### Why macro F1?

It weights each class equally, so the majority class cannot dominate the selection metric. It is still imperfect when classes have very few records; I also need to inspect class-specific recall and the confusion matrix.

### Why scale only SVM and KNN?

These methods rely on distances or margins and are sensitive to feature magnitude. Tree split decisions are based on thresholds and generally do not require standardization.

### Why use a pipeline?

The imputer/scaler and estimator stay together. During cross-validation each fold fits preprocessing from its own training fold, reducing leakage risk and keeping inference transformations consistent.

### Why is perfect model performance not enough to claim a perfect real-world model?

Evaluation is only on this workbook's rows. The label-generation process, sampling protocol, and independent test source are unknown, and a random split can place closely related measurements on both sides. A separate external dataset or grouped validation is needed to test generalization.

### What does a 100% tree probability mean?

It is the model's predicted class probability from the tree, not calibrated scientific certainty. It can be overconfident, especially on data similar to training rows. The UI shows a model score and includes a disclaimer.

### Does the application explain an individual prediction?

Not fully yet. For tree models, the API reports global tree feature importance alongside the input and dataset median. That importance describes the model overall, not a causal explanation or a reliable per-sample attribution. For non-tree models the current contribution values are zeros, not computed explanations. This is a known feature gap; do not call it SHAP or local explainability.

### Why SQLite?

It avoids a separate server for a local student prototype and makes history persistence simple. For hosted deployment, the storage must use a persistent disk or a managed database; ephemeral filesystems can lose SQLite data.

### What is the API's role?

It validates incoming values, calls the inference service, returns structured output, and persists the prediction. This separates UI rendering from model execution and provides a stable interface for future clients.

### Why FastAPI?

It has type-driven request validation through Pydantic, supports asynchronous/web API patterns, and generates OpenAPI/Swagger documentation automatically.

### What is the role of React and TypeScript?

React builds reusable, stateful screens; TypeScript improves development-time checking of component and data use. Vite provides the development server and production bundling.

### What would you improve next?

1. Document source/license and dataset collection details.
2. Investigate label-generation and possible sample/site/time grouping.
3. Add group-based or temporal validation and an external test dataset.
4. Tune hyperparameters only within training folds.
5. Add calibration analysis and genuine local explanations such as appropriate permutation/SHAP analysis, with clear caveats.
6. Configure the API URL for deployment and choose persistent hosted storage.
7. Add richer tests for history filtering/deletion and frontend interactions.

## 10. Claims to avoid in the viva

- “It recognizes every type of soil” — it predicts one workbook's `Soil_Condition` labels.
- “It uses moisture, sand, clay, or organic matter” — only the seven listed workbook measurements are model inputs.
- “It has 100% real-world accuracy” — perfect scores are internal evaluation results and require independent validation.
- “It is hyperparameter tuned” — current code uses fixed baseline settings and does not run a search.
- “The feature contribution chart explains this exact prediction” — current tree importance is global, and non-tree contributions are placeholders of zero.
- “The model confidence is scientifically calibrated certainty” — probabilities are estimator scores, not calibrated confidence.
- “The dataset is publicly licensed/verified” — the workbook's source/license was not supplied or established.

## 11. One-minute closing summary

> SoilSense AI demonstrates a complete local ML lifecycle: inspecting a real supplied workbook, choosing only available sensor measurements, excluding derived columns that risk leakage, comparing five classifiers through stratified validation, serving the selected pipeline through FastAPI, persisting predictions, and displaying real metrics in a React dashboard. The most important limitation is that the workbook's origin and sampling design are undocumented, and very high internal scores do not prove generalization. The next scientific step is independent or group-aware validation, not a stronger accuracy claim.
