# Crop Recommendation from Soil and Climate Data

Recommend which of 22 crops to plant from seven soil and climate measurements — nitrogen (N), phosphorus (P), potassium (K), temperature, humidity, soil pH, and rainfall.

**Best model: Random Forest — test accuracy 0.9955 (438 of 440 test rows correct), 5-fold cross-validation accuracy 0.9938.**

## Results

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC OVR (macro) | CV accuracy |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.9955** | **0.9957** | **0.9955** | **0.9955** | **1.0000** | **0.9938** |
| Logistic Regression | 0.9886 | 0.9891 | 0.9886 | 0.9886 | 1.0000 | 0.9727 |
| XGBoost | 0.9795 | 0.9804 | 0.9795 | 0.9795 | 0.9999 | 0.9864 |
| kNN (k=5) | 0.9682 | 0.9705 | 0.9682 | 0.9681 | 0.9986 | 0.9585 |

- **Data:** 2,200 rows, 22 crops with 100 rows each, 7 numeric features. 0 missing values, 0 duplicate rows.
- **Split:** stratified 80/20 — 1,760 train, 440 test (20 per crop), seed 42.
- **Features:** the 7 raw measurements plus 6 engineered ones — total NPK, each nutrient's share of total NPK, a temperature–humidity index, and distance of soil pH from neutral 6.5 — for 13 features in total.
- **Per-class F1 (Random Forest):** 1.0000 for 18 of 22 crops; lowest are blackgram 0.9744, rice 0.9744, maize 0.9756, jute 0.9756. Only 2 errors in 440 test rows.
- **Most important features:** rainfall 0.1729, humidity 0.1463, K 0.1226, P 0.0939.
- **No overfitting:** train accuracy 1.0000 vs test accuracy 0.9955 — a gap of 0.0045. Cross-validation (0.9938), learning-curve final validation (0.992), and held-out test (0.9955) all agree.
- **Confidence:** mean top probability 0.9397; 78.86% of test rows predicted with confidence ≥ 0.90.
- **Prediction demo:** 3 random test rows (seed 42) — mothbeans, mungbean, kidneybeans — all 3 predicted correctly.

## What is in this repo

- `23-crop-recommendation-99-45-github.ipynb` — the full notebook, 33 code cells, fully executed with stored outputs. It covers data checks, exploratory plots, feature engineering, the four-model comparison, cross-validation, train/test gap analysis, learning curve, confidence audit, and the final prediction demo.
- `REPORT.md` — the full write-up: abstract, gap, innovation, methodology, dataset, results with tables and graphs, validation, prediction demo, future plan, references, and reproducibility.
- `figures/` — the 12 figures from the notebook's executed outputs.

## Figures

**Feature distributions:**

![Feature distributions](figures/fig_distributions.png)

**Rainfall by crop:**

![Rainfall by crop](figures/fig_rainfall_by_crop.png)

**Correlation heatmap:**

![Correlation heatmap](figures/fig_correlation_heatmap.png)

**Mean feature value per crop:**

![Mean feature value per crop](figures/fig_mean_feature_per_crop.png)

**Confusion matrix (Random Forest):**

![Confusion matrix](figures/fig_confusion_matrix.png)

**Per-class F1 (Random Forest):**

![Per-class F1](figures/fig_per_class_f1.png)

**Random Forest feature importance:**

![Random Forest feature importance](figures/fig_feature_importance.png)

**Learning curve (Random Forest):**

![Learning curve](figures/fig_learning_curve.png)

**Temperature by crop:**

![Temperature by crop](figures/fig_temperature_by_crop.png)

**Soil pH by crop:**

![Soil pH by crop](figures/fig_ph_by_crop.png)

**Nitrogen vs phosphorus, coloured by crop:**

![Nitrogen vs Phosphorus by crop](figures/fig_n_vs_p_scatter.png)

**Humidity vs rainfall, coloured by crop:**

![Humidity vs Rainfall by crop](figures/fig_humidity_vs_rainfall_scatter.png)

## How to run it

1. Put `Crop_recommendation.csv` beside the notebook.
2. Install pandas, NumPy, matplotlib, seaborn, scikit-learn, and XGBoost.
3. Run all 33 cells top to bottom in a Python 3 kernel. All seeds are fixed at 42, so the split, cross-validation, and demo draw repeat exactly. The notebook writes `results_summary.csv` with the four models' test and cross-validation numbers.

See `REPORT.md` for the full methodology, the per-class report, and the validation verdict.
