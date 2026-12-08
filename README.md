# GlucoSense AI

### Explainable Diabetes-Outcome Prediction & Analytics

GlucoSense AI is an educational machine-learning portfolio project that demonstrates end-to-end tabular binary classification, leakage-free scikit-learn preprocessing, model comparison with cross-validated ROC-AUC selection, strict bundle/input validation, SHAP model explainability, automated testing, and an interactive Streamlit interface.

> **Important Medical Disclaimer:** This project is for **educational and demonstration purposes only**. It is not a medical device, does not provide a clinically validated risk estimate, does not diagnose, screen, or treat diabetes, and must not be used for healthcare decisions. Outputs reflect patterns learned from a small historical dataset rather than an individual's clinical risk. **Do not enter real or identifiable patient information.**

---

## Features

- **Exploratory Data Analysis (EDA):** Visualizes feature distributions, correlations, missing clinical zeros, outlier patterns, and unweighted F1 tuning experiments in `notebooks/GlucoSense_AI_Analysis.ipynb`.
- **Dataset-Specific Missing-Value Handling:** Converts biologically implausible `0` values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` (`ZERO_AS_MISSING`) into `NaN` and applies training-fold median imputation inside each scikit-learn `Pipeline` (preserving valid `0` counts in `Pregnancies`).
- **Multi-Model Pipeline Comparison:** Evaluates `Logistic Regression`, a sigmoid-calibrated `Support Vector Machine` (`CalibratedClassifierCV` wrapping `SVC` with `ensemble=False`), and `Random Forest`, all configured with `class_weight="balanced"`.
- **Stratified Cross-Validation & Held-Out Test Evaluation:** Selects the strongest model using 5-fold stratified cross-validated ROC-AUC on the training split and evaluates the selected pipeline once on an untouched 20% held-out test set (`ROC-AUC`, accuracy, precision, recall, F1, and confusion matrix).
- **Centralized Inference & Schema Validation (`src/inference.py`):** Validates serialized bundle keys, non-empty `model_name`, non-blank/non-duplicate `feature_columns`, probability bounds/shapes from `predict_proba()`, and numeric finite user inputs.
- **Interactive Streamlit Demo (`app.py`):** Scores hypothetical inputs through `predict_risk()`, verifies that loaded bundle feature names and order match the Streamlit form before rendering, and notifies users when clinical zeros are imputed.
- **Global & Local SHAP Explanations (`src/explain.py`):** Exports held-out test feature importance during training and computes per-prediction additive SHAP breakdowns in the Streamlit app.
- **Automated Tests & CI:** Includes `pytest` unit/integration/UI coverage under `tests/` and a GitHub Actions workflow in `.github/workflows/tests.yml`.

---

## Dataset

This project expects the public **Pima Indians Diabetes** CSV dataset placed locally at:

```text
data/raw/diabetes.csv
```

- **Input features (`FEATURE_COLUMNS`, 8 columns):** `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`
- **Target column (`TARGET_COLUMN`):** `Outcome` (binary `0` or `1`)
- **Git exclusion:** `data/raw/*.csv` is excluded in `.gitignore`, so the CSV is **not** committed to this repository. Obtain a copy from a public host, verify its license and attribution requirements before use, and save it as `data/raw/diabetes.csv` (see `data/raw/README.md`).

---

## Installation & Execution (Windows PowerShell)

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(On macOS/Linux, activate with `source .venv/bin/activate`.)*

### 2. Place the dataset locally

Save the CSV at:

```powershell
data\raw\diabetes.csv
```

### 3. Train and evaluate the model pipeline

```powershell
python -m src.train --data data/raw/diabetes.csv
```

This compares the three candidate pipelines using 5-fold stratified cross-validation (`roc_auc`), refits the highest-scoring pipeline on `X_train`, evaluates once on `X_test`, computes SHAP background samples and global feature importance, and writes:

- `artifacts/glucosense_model.joblib`
- `artifacts/metrics.json`

Optional custom output directory: `--output-dir path\to\dir`.

### 4. Launch the Streamlit application

```powershell
streamlit run app.py
```

Train the model first so `artifacts/glucosense_model.joblib` exists before launching the app (`artifacts/metrics.json` is also read if present for global SHAP importance).

### 5. Run the automated test suite

```powershell
pytest -q
```

### 6. Optional: Exploratory notebook dependencies & opening the notebook

To run `notebooks/GlucoSense_AI_Analysis.ipynb` (which adds `seaborn` visualizations and requires an IPython kernel beyond production/CI packages):

```powershell
pip install -r requirements-notebooks.txt
jupyter lab notebooks/GlucoSense_AI_Analysis.ipynb
```

You can also open `notebooks/GlucoSense_AI_Analysis.ipynb` directly in VS Code or Jupyter Notebook after installing `requirements-notebooks.txt`. Note that the notebook tracks an exploratory, **unweighted F1-tuned** experiment and is kept intentionally separate from the production `class_weight="balanced"` ROC-AUC pipeline in `src/train.py`.

---

## Repository Structure

```text
.
├── .github/
│   └── workflows/
│       └── tests.yml                     # CI workflow running pytest -q on Python 3.12
├── artifacts/                            # Locally generated model & metrics (gitignored)
├── data/
│   └── raw/
│       └── README.md                     # Local dataset placement instructions (CSV gitignored)
├── notebooks/
│   └── GlucoSense_AI_Analysis.ipynb      # Cleaned EDA & unweighted F1 modeling notebook
├── src/
│   ├── __init__.py
│   ├── train.py                          # Preprocessing, CV model selection, SHAP & artifact export
│   ├── inference.py                      # Bundle, feature schema, finite-input & probability checks
│   └── explain.py                        # Training background sampling and SHAP explanation helpers
├── tests/
│   ├── test_app.py                       # Streamlit AppTest UI, SHAP rendering & schema mismatch tests
│   ├── test_explain.py                   # SHAP shape, finite outputs, additivity & zero-imputation tests
│   ├── test_inference.py                 # Bundle validation, duplicate features, inputs & predict_risk tests
│   ├── test_schema.py                    # Feature schema and pipeline step tests
│   └── test_training_artifacts.py        # End-to-end training artifact and metrics export checks
├── .gitignore                            # Excludes data/raw/*.csv, artifacts/, *.joblib, *.pkl, .venv/
├── app.py                                # Streamlit demo interface with SHAP visualizations
├── README.md
├── requirements.txt                      # Core application, training, SHAP, and test dependencies
└── requirements-notebooks.txt            # Optional notebook tooling (-r requirements.txt + seaborn, ipykernel)
```

Generated training artifacts (`artifacts/`, `*.joblib`, legacy `*.pkl`, `model_comparison_results.csv`) and raw dataset files (`data/raw/*.csv`) are excluded from Git tracking via `.gitignore`.

---

## Machine Learning Methodology

1. **Schema validation & domain cleaning (`src/train.py`):** `load_dataset()` verifies required columns, coerces numeric inputs, replaces `0` with `NaN` in `ZERO_AS_MISSING`, and validates binary `{0, 1}` targets.
2. **Train/test separation:** Splits the dataset into stratified 80% training (`614` rows on the 768-row CSV) and 20% held-out test (`154` rows) sets using `random_state=42` before any imputation, scaling, or SHAP background extraction.
3. **Leakage-free preprocessing pipelines:** Each candidate wraps `SimpleImputer(strategy="median")` followed by `StandardScaler()` ahead of its estimator so fold statistics are learned strictly from training splits.
4. **Candidate models & calibrated SVM:**
   - `Logistic Regression`: `LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)`
   - `Support Vector Machine`: `CalibratedClassifierCV` with `estimator=SVC(kernel="rbf", class_weight="balanced", random_state=42)`, `method="sigmoid"`, `cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, and `ensemble=False`. Using `CalibratedClassifierCV(..., ensemble=False)` replaces the deprecated `SVC(probability=True)` parameter: it maps out-of-fold SVM decision values to `[0, 1]` scores via sigmoid scaling while predicting with a single `SVC` fitted on the training fold. This produces probability-scaled scores required for ROC-AUC comparison and SHAP, but **does not guarantee calibrated or clinically accurate risk probabilities**.
   - `Random Forest`: `RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)`
5. **Cross-validation & held-out evaluation:** Models are compared via 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` using `roc_auc`. The highest mean CV ROC-AUC candidate is refitted on `X_train` and scored **once** on the untouched `X_test` split (`decision_threshold = 0.5`) to provide an unbiased estimate of generalization without leaking test data into model selection.

---

## Explainability

- **Global importance (`compute_global_importance()`):** Evaluates mean absolute SHAP contributions across the held-out test split during `src/train.py` and writes sorted rankings to `artifacts/metrics.json` so `app.py` can render the global chart without reading raw CSV files.
- **Individual explanations (`explain_prediction()`):** Explains single-sample class-1 probability outputs in `app.py` and checks additive consistency (`base_value + sum(shap_values) ≈ predicted_probability` within `1e-4`).
- **Interpretation caveat:** SHAP values quantify how this model weighted input features to arrive at its output—they explain **model behavior**, not medical causation, clinical etiology, or personal disease risk.
- **Documented SHAP limitations (`src/explain.py`):**
  - Uses `shap.maskers.Independent`, which perturbs features independently rather than conditioning on correlated measurements (such as `Glucose`, `Insulin`, and `BMI`), potentially evaluating off-manifold combinations.
  - Background distributions are capped at `50` stratified rows sampled from `X_train` (`MAX_BACKGROUND_SAMPLES = 50`), so baselines (`base_value`) and attributions are conditioned on that training subsample.
  - Explanations operate on post-imputation values (`_prepare_for_shap()`), meaning a `0` entry in a `ZERO_AS_MISSING` column is attributed using its imputed training median rather than raw `0`.
  - Expects a scikit-learn `Pipeline` containing a fitted `"imputer"` step (`pipeline.named_steps["imputer"]`).

---

## Results (Historical Dataset & Evaluation Split Only)

Metrics recorded in `artifacts/metrics.json` from training on `data/raw/diabetes.csv` (`768` total rows; `614` train / `154` held-out test):

### 5-Fold Cross-Validation ROC-AUC (`X_train`)

| Model | Mean CV ROC-AUC |
| :--- | :---: |
| **Logistic Regression** *(selected)* | **0.8444** |
| Support Vector Machine (calibrated) | 0.8371 |
| Random Forest | 0.8294 |

### Held-Out Test Metrics — Logistic Regression (`n = 154`, threshold = `0.50`)

| Metric | Score |
| :--- | :---: |
| ROC-AUC | 0.8126 |
| Accuracy | 0.7338 |
| Precision | 0.6032 |
| Recall | 0.7037 |
| F1 Score | 0.6496 |

Confusion matrix (`[[TN, FP], [FN, TP]]`): `[[75, 25], [16, 38]]`

Global SHAP mean absolute contribution ranking on the `154` held-out test rows: `Glucose` (`0.1871`), `BMI` (`0.1002`), `Pregnancies` (`0.0547`), `DiabetesPedigreeFunction` (`0.0365`), `Age` (`0.0262`), `Insulin` (`0.0046`), `BloodPressure` (`0.0017`), `SkinThickness` (`0.0017`).

*These results apply strictly to this historical dataset split and must not be interpreted as clinical performance.*

---

## Limitations & Responsible Use

- **Small, historical, population-specific dataset:** Evaluated using a dataset of `768` historical records representing a narrow population, with `614` records used for training and `154` held out for testing; model behavior may not generalize to other demographics or clinical settings.
- **Substantial missingness in raw measurements:** Features such as `Insulin` and `SkinThickness` contain large numbers of clinical zeros (`374` and `227` rows respectively), making predictions sensitive to median imputation assumptions.
- **No clinical validation:** Neither cross-validation nor held-out split metrics establish clinical safety, diagnostic accuracy, or calibration for patient care.
- **Fixed threshold (`0.50`):** The demo uses a fixed `0.50` cutoff on balanced-class probabilities rather than a clinically tuned operating point.
- **Privacy:** Never submit real patient records or identifiable health information.

---

## Future Enhancements

- Add empirical probability calibration diagnostics (e.g., reliability curves and Brier scores on held-out evaluations).
- Compare conditional/correlated SHAP masking strategies against `shap.maskers.Independent`.
- Expose optional operating-threshold inspection in the Streamlit UI with clear precision/recall trade-off guidance.
- Evaluate external validation datasets and complete a formal privacy and responsible-use review before any public deployment.

---

## Author

**Shreyash Mankar**  
BSc Computer Science (AI & Data Science)

---

If you use or adapt this project, please preserve original dataset attribution and license requirements.
