# Heart Disease Prediction using Machine Learning

MSc Data Science Individual Project (7PAM2002), Semester C 2025/26
Rishitha Uppalapati (23084996) — Supervisor: Sunaina Sharvy
University of Hertfordshire

## What this project does
Compares three machine learning models — Logistic Regression, Random Forest and XGBoost — for
predicting the presence of heart disease from patient clinical data, and looks at which clinical
features most influence the prediction.

**Research question:** Which model most accurately predicts the presence of heart disease from
patient clinical data, and which clinical features most strongly influence the prediction?

## Dataset
UCI Cleveland Heart Disease dataset (303 records, 13 clinical features), licence CC BY 4.0.
Source: https://archive.ics.uci.edu/dataset/45/heart+disease
The data file `processed.cleveland.data` is included in this repository.

## Files
- `Heart_Disease_Project.ipynb` — the full analysis notebook (with outputs saved)
- `processed.cleveland.data` — the dataset
- `README.md` — this file

## How to run
1. Install the requirements:
   ```
   pip install pandas numpy scikit-learn xgboost matplotlib seaborn shap
   ```
2. Keep `processed.cleveland.data` in the same folder as the notebook.
3. Open `Heart_Disease_Project.ipynb` and run all cells top to bottom.
   (In Google Colab, run the first cell to upload the data file, then Run all.)

## Method (summary)
Load data → drop 6 rows with missing values (303→297) → convert the 0–4 target to 0/1 →
80/20 stratified train/test split → scale features (fit on training data only) → train the three
models → evaluate on accuracy, precision, recall, F1 and ROC-AUC → 5-fold cross-validation →
GridSearchCV tuning → feature importance and SHAP.

## Main result
On a single train/test split Random Forest scored highest (accuracy 0.867). Under 5-fold
cross-validation the ranking changed: Logistic Regression 0.825, Random Forest 0.805, XGBoost 0.801.
On this small dataset a single split gives an over-confident result, so cross-validation is used for
the final comparison. The simpler, interpretable model performs as well as the ensembles here.
