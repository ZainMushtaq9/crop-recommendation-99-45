# Crop Recommendation — Accuracy
An ML notebook, with a full 30-cell EDA,
model training and validation.
Training and results are identical to the checked baseline (same data, same
label-encoding preprocessing, same 5 models and grid searches). Only the
variable names were renamed consistently throughout the notebook, and a full
30-cell EDA (EDA 1–30) was added. No new models were added and nothing in the
training pipeline was changed, except two compatibility fixes forced by
scikit-learn 1.9.1 (`base_estimator` → `estimator`; `liblinear` → `saga` for
Logistic Regression — see `REPORT.md` Section 4). The notebook split had no
seed; this rebuild fixes seed 42 so the numbers reproduce exactly.
- **Dataset:** Crop Recommendation Dataset — 2,200 rows, 7 features, 22 crop classes (100 rows each, perfectly balanced)
- **Notebook:** `crop-recommendation-99-45.ipynb` (46 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=550, seed 42)
These numbers were produced by running the code. Random Forest scores **0.9945 (547 of 550)**.
| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) |
|---|---|---|---|---|---|
| Random Forest | **0.9945** | 0.9948 | 0.9945 | 0.9945 | 0.9945 |
| Bagging | **0.9964** | 0.9965 | 0.9964 | 0.9964 | 0.9964 |
| SVC | **0.9964** | 0.9966 | 0.9964 | 0.9964 | 0.9964 |
| Logistic Regression | 0.9364 | 0.9389 | 0.9364 | 0.9363 | 0.9363 |
| Decision Tree | 0.9891 | 0.9893 | 0.9891 | 0.9891 | 0.9891 |
5-fold CV (full data, n=2,200): Random Forest 0.9932, Bagging 0.9945, SVC
0.9855, Logistic Regression 0.9491, Decision Tree 0.9873.
Strongest features: rainfall and humidity (see `outputs/tables/feature_importance.csv`).
The 22 classes are well separated — each crop has a narrow band of nutrients,
temperature, humidity, pH and rainfall — which is why ~99% accuracy is
plausible on this clean, balanced dataset. It will not transfer unchanged to
messy field data.
![Target balance](outputs/figures/eda05_target_balance.png)
![Correlation heatmap](outputs/figures/eda11_correlation_heatmap.png)
![Per-crop mean profiles](outputs/figures/eda29_crop_profiles.png)
![Confusion matrix](outputs/figures/confusion_matrix.png)
![Test accuracy comparison](outputs/figures/model_comparison.png)
![Feature importance](outputs/figures/feature_importance.png)
## What's inside
- `crop-recommendation-99-45.ipynb` — clean notebook: 46 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
preprocessing (label encoding), 5 models + GridSearchCV tuning, validation (CV, confusion matrix, per-class report, feature importance)
- `data/Crop_recommendation.csv` — dataset (2,200 rows)
- `outputs/figures/` — 26 PNG charts
- `outputs/tables/` — 29 CSV tables (model comparison, CV, classification report, dataset summary, …)
- `outputs/crop_recommendation_rf.joblib` — trained Random Forest model
## How to run
```bash
cd 23-crop-recommendation-99-45
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
crop-recommendation-99-45.ipynb \
--output crop-recommendation-99-45.ipynb \
--ExecutePreprocessor.timeout=7200
```
Runs in about 15–35 minutes depending on machine load and regenerates `outputs/figures/` and `outputs/tables/`.
