# GlucoSense AI
### Explainable Diabetes Risk Prediction & Analytics

GlucoSense AI is an educational machine-learning project that explores how structured health data can be used to estimate diabetes-related risk patterns. It combines exploratory data analysis, leakage-aware preprocessing, model comparison, evaluation, and a small Streamlit interface.

> **Important:** This project is for learning and demonstration only. It is not a medical device, does not diagnose diabetes, and must not be used to make healthcare decisions. Predictions are model estimates from a limited public dataset and are not a substitute for advice or testing from a qualified healthcare professional.

## Project goals

- Build a reproducible classification workflow with a clear train/test separation.
- Handle missing or implausible zero values in selected clinical measurements.
- Compare baseline classification models using cross-validation.
- Evaluate the selected model with more than accuracy: ROC-AUC, precision, recall, F1, and a confusion matrix.
- Provide a simple interface for exploring model output while communicating its limitations.

## Dataset

This project is designed for the **Pima Indians Diabetes Database** commonly distributed as `diabetes.csv`. The expected target column is `Outcome` and the input columns are:

`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`.

The dataset is not committed to this repository. Obtain a copy from a legitimate public dataset host, review its license and provenance, and place the CSV at `data/raw/diabetes.csv`. Do not upload private or identifiable health information.

## Quick start

### 1. Create an environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Add the dataset

Place the file at:

```
data/raw/diabetes.csv
```

### 3. Train and evaluate

```bash
python -m src.train --data data/raw/diabetes.csv
```

The script compares Logistic Regression, Support Vector Machine, and Random Forest pipelines using stratified cross-validation, selects the strongest mean cross-validation ROC-AUC, evaluates it once on the held-out test set, and saves artifacts under `artifacts/`.

### 4. Launch the demo

```bash
streamlit run app.py
```

Train the model before launching the app.

## Repository structure

```
.
├── app.py
├── artifacts/              # generated locally; not committed
├── data/
│   └── raw/                # place diabetes.csv here; not committed
├── notebooks/
│   └── Diabetes_Prediction.ipynb
├── src/
│   ├── __init__.py
│   └── train.py
├── tests/
│   └── test_schema.py
├── .gitignore
├── requirements.txt
└── README.md
```

The original exploratory notebook is retained at the repository root. The Python training script provides a reproducible path for running the workflow outside Google Colab.

## Methodology

1. Validate the expected columns and target values.
2. Split the data into stratified training and test sets.
3. Apply median imputation and scaling inside each model pipeline, so preprocessing is fitted only on training folds.
4. Compare candidate models with stratified five-fold cross-validation using ROC-AUC.
5. Refit the selected pipeline on the training set and evaluate on the untouched test set.
6. Save the model and evaluation metrics for the demo.

For this dataset, zero values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI are treated as missing measurements before imputation. This is a dataset-specific assumption and is documented here rather than silently applied to every column.

## Limitations and responsible use

- The dataset is small, historical, and specific to a limited population; results may not generalize to other groups or settings.
- Model performance on a held-out split is not evidence of clinical validity.
- A probability score is not an individual's actual probability of developing diabetes.
- The demo is not intended for diagnosis, screening, treatment, or clinical decision-making.
- Do not enter real patient data into this demo.

## Planned improvements

- Add deeper EDA and visual analysis.
- Add threshold analysis, calibration, and precision-recall curves.
- Add model explainability with appropriate caveats.
- Add automated tests and continuous integration.
- Deploy a public demo only after reviewing privacy, security, and responsible-use considerations.

## Author

**Shreyash Mankar**  
BSc Computer Science (AI & Data Science)

---

If you use or adapt this project, please preserve the dataset's original attribution and license terms.
