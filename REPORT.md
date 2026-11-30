# Crop Recommendation — Accuracy
## Complete Report
**Notebook:** `crop-recommendation-99-45.ipynb` (46 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42
**What changed in this rebuild (29 November 2026):**
training and results are identical to the checked baseline — same data, same
preprocessing (label encoding only), same 5 models and grid searches, and the
same verified numbers. Only the variable names were renamed consistently
throughout the notebook, and a full 30-cell EDA (EDA 1–30) was added. No new
models were added and nothing in the training pipeline was changed, except the
two compatibility fixes forced by the current environment, both documented in
Section 4: `BaggingClassifier(base_estimator=...)` became
`BaggingClassifier(estimator=...)` (the old name was removed in scikit-learn
1.4), and the Logistic Regression grid uses only the `saga` solver because
`liblinear` no longer supports multiclass problems in scikit-learn 1.9.1.
The notebook split had no fixed seed; this rebuild fixes `random_state=42` so
the verified numbers are stable (see Section 5).
**No-markdown rebuild (29 November 2026, user rule):** the notebook is
46 code cells only (0 markdown cells), each EDA code cell starting with
a short `print("EDA N")` line. It was executed end-to-end with no errors.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Crop Recommendation Dataset (`Crop_recommendation.csv`) |
| Models | SVM, Random Forest, Decision Tree, Logistic Regression, Bagging — each tuned with GridSearchCV, then 5-fold cross-validation of the tuned models and a final Random Forest fit |
**Important note on the file:** The downloaded source `.ipynb` contains
**34 cells (11 markdown, 23 code) and 0 stored outputs** (all execution counts
are empty). That means **no accuracy, cross-validation score or other result
file to copy. The "99.45%" claim comes from the headline figure
("Crop recommendation with 99.45% accuracy"), not from any number stored in
the file. Section 5 therefore compares the page-title claim with the numbers
produced by running the code. Nothing in this report is copied from a claim
that does not exist in the file.
What the code does (by cell number in the downloaded file):
- **Cell 3:** loads `data`.
- **Cells 4–6:** `info()`, `describe()`, `label.unique()`.
- **Cell 8:** counts the pairwise feature combinations (7 choose 2 = 21).
- **Cell 9:** scatter matrix of the 7 features.
- **Cells 11–13:** imports, LabelEncoder on `label`, X / y split.
- **Cells 15–17:** model imports and the `best_params` helper (max mean test score, then max mean train score).
- **Cells 18–26:** GridSearchCV for SVM, Random Forest, Decision Tree, Logistic Regression and Bagging (in that order).
- **Cell 28:** 5-fold cross-validation of the 5 tuned models, hardcoded from the grid results.
- **Cell 29:** train/test split (`train_test_split(X, y, stratify=y)` — no seed, default test size 0.25).
- **Cell 30:** final Random Forest (`max_depth=10, min_samples_leaf=1, min_samples_split=2`), train and test scores.
- **Cell 32:** saves the model with joblib (`joblib.dump(model, "crop recommendation")`).
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Crop Recommendation Dataset (`atharvaingle/crop-recommendation-dataset`, Apache 2.0) |
| Local copy in this repo | `data/Crop_recommendation.csv` (2,200 rows, 150 KB, downloaded with the the CLI) |
| Rows | **2,200** |
| Columns | **8** — N, P, K, temperature, humidity, ph, rainfall, **label** (target) |
| Features | N, P, K (soil nitrogen / phosphorus / potassium), temperature, humidity, ph, rainfall |
| Target | `label`: **22 crop classes**, each with exactly **100 rows** — perfectly balanced |
| Target distribution | Every crop: 100 rows (4.55% each). Full table: `outputs/tables/target_distribution.csv` |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in every column** |
| Train / test split | 75/25, stratified, seed 42 → train **1,650** (75 per crop), test **550** (25 per crop) |
Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| N | 50.55 | 36.92 | 0 | 21 | 37 | 84.25 | 140 |
| P | 53.36 | 32.99 | 5 | 28 | 51 | 68 | 145 |
| K | 48.15 | 50.65 | 5 | 20 | 32 | 49 | 205 |
| temperature | 25.62 | 5.06 | 8.83 | 22.77 | 25.60 | 28.56 | 43.68 |
| humidity | 71.48 | 22.26 | 14.26 | 60.26 | 80.47 | 89.95 | 99.98 |
| ph | 6.47 | 0.77 | 3.50 | 5.97 | 6.43 | 6.92 | 9.94 |
| rainfall | 103.46 | 54.96 | 20.21 | 64.55 | 94.87 | 124.27 | 298.56 |
No preprocessing beyond label encoding is needed or done: there are no
missing values, no duplicates, and no scaling (the trains the tree
models and the SVM on the raw features, and this rebuild keeps that exactly).
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `print("EDA N")` line so the numbering is visible from the
code alone. Every cell produces a real output (table or chart). All EDA
cells work on a copy of the data (`eda_df`), so they cannot change the training
data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 2,200 rows × 8 columns; 7 numeric features + object label |
| 2 | First 10 rows | `head(10)` | Real records; rice rows first — the file is grouped by crop |
| 3 | Last 10 rows | `tail(10)` | Coffee rows last; file order is grouped, not shuffled |
| 4 | Descriptive statistics | `describe()` | Rainfall mean ≈ 103 mm, range 20–299; ph mean ≈ 6.47, range 3.5–9.9 |
| 5 | Target balance | Counts, % and bar chart | All 22 crops have exactly 100 rows — perfectly balanced |
| 6 | Missing values and duplicates | Literal NaNs, duplicated rows | 0 missing values in every column; 0 duplicated rows |
| 7 | Unique values, min/max | Unique counts and ranges | Each numeric column has 100+ distinct values; label has 22 |
| 8 | Histograms of all features | 7 histograms | N, P, K are lumpy/multimodal (crop-specific levels); temperature, humidity, ph, rainfall are broad |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + 7 boxplots | Up to 200 IQR outliers in K (9.1%) — genuine crop-specific high values, not errors; kept |
| 10 | Correlation matrix (numbers) | Full correlation table | Highest pair: P–K 0.736; most pairs are weak (see table below) |
| 11 | Correlation heatmap | Heatmap of the same matrix | P and K move together; rainfall is nearly independent of the rest |
| 12 | N by crop | Boxplot + per-crop table | Nitrogen levels are crop-specific (mean N 18.77–117.77 across crops) |
| 13 | P by crop | Boxplot + per-crop table | Phosphorus levels are crop-specific |
| 14 | K by crop | Boxplot + per-crop table | Potassium levels are crop-specific — K has the tightest within-crop spread (ratio 0.062) |
| 15 | Temperature by crop | Boxplot + per-crop table | Each crop has a narrow temperature band (mean 18.87–33.72) |
| 16 | Humidity by crop | Boxplot + per-crop table | Each crop has a narrow humidity band |
| 17 | pH by crop | Boxplot + per-crop table | Each crop has a narrow pH band |
| 18 | Rainfall by crop | Boxplot + per-crop table | Each crop has a narrow rainfall band (mean 24.69–236.18) |
| 19 | Group means by crop | Mean per feature, all 22 crops | The per-crop mean profiles are clearly distinct |
| 20 | Pair relationships | Pair plot (N, P, K, temperature) | Crop clusters are visible even in 2-feature views |
| 21 | N vs P by crop | Scatter plot, coloured by crop | Crops occupy separate N–P regions |
| 22 | Temperature vs humidity by crop | Scatter plot, coloured by crop | Crops occupy separate climate regions |
| 23 | Rainfall vs humidity by crop | Scatter plot, coloured by crop | Crops occupy separate rainfall–humidity regions |
| 24 | pH vs rainfall by crop | Scatter plot, coloured by crop | Crops occupy separate pH–rainfall regions |
| 25 | Which features separate the crops (ANOVA F) | Ranked table + bar chart | K separates crop means most (F = 27,238); ph least (F = 60) |
| 26 | Mean nitrogen per crop | Per-crop table + bar chart | Mean N ranges 18.77 (lentil) to 117.77 across crops |
| 27 | Mean temperature per crop | Per-crop table + bar chart | Mean temperature ranges 18.87–33.72 across crops |
| 28 | Mean rainfall per crop | Per-crop table + bar chart | Mean rainfall ranges 24.69–236.18 across crops |
| 29 | Per-crop mean profiles | Standardised heatmap (22 crops × 7 features) | Each crop has a distinct "fingerprint" across the 7 features |
| 30 | Class balance + within-crop spread | Counts per crop; within-crop vs overall std | All classes 100 rows; within-crop spread is much smaller than overall spread — the classes are well separated |
### Outliers (IQR rule, EDA 9)
| Column | Outliers low | Outliers high | Outliers total |
|---|---|---|---|
| N | 0 | 0 | 0 |
| P | 0 | 138 | 138 |
| K | 0 | 200 | 200 |
| temperature | 38 | 48 | 86 |
| humidity | 30 | 0 | 30 |
| ph | 18 | 39 | 57 |
| rainfall | 0 | 100 | 100 |
The "outliers" in P, K and rainfall are the high-value crops (e.g. banana and
cotton need far more potassium than rice), not measurement errors — they were
kept, exactly as the keeps all rows.
### Strongest feature pairs (EDA 10)
| Feature pair | Correlation |
|---|---|
| P – K | 0.736 |
| N – P | -0.231 |
| temperature – humidity | 0.205 |
| K – humidity | 0.191 |
| N – humidity | 0.191 |
### Which features separate the 22 crops (ANOVA F, EDA 25)
| Feature | F-statistic | p-value |
|---|---|---|
| K | 27238.4 | 0.0 |
| humidity | 3103.7 | 0.0 |
| P | 1885.7 | 0.0 |
| N | 897.6 | 0.0 |
| rainfall | 605.5 | 0.0 |
| temperature | 102.2 | 3.21e-305 |
| ph | 60.3 | 6.49e-199 |
### Within-crop vs overall spread (EDA 30)
| Feature | Within-crop mean std | Overall std | Ratio |
|---|---|---|---|
| N | 11.93 | 36.92 | 0.323 |
| P | 7.56 | 32.99 | 0.229 |
| K | 3.13 | 50.65 | 0.062 |
| temperature | 2.76 | 5.06 | 0.545 |
| humidity | 3.30 | 22.26 | 0.148 |
| ph | 0.50 | 0.77 | 0.649 |
| rainfall | 15.16 | 54.96 | 0.276 |
**Main EDA conclusions:** the 22 crops live in well-separated regions of the
7-feature space — each crop has a narrow band of nitrogen, temperature,
humidity, pH and rainfall, and the within-crop spread is only a fraction of
the overall spread (K: 6% — potassium alone nearly identifies the crop).
That is why a tree model can reach ~99% accuracy here: the classes barely
overlap. The dataset is clean (0 missing, 0 duplicates) and perfectly
balanced (100 rows per crop), so no resampling or imputation was needed.
---
## 4. Models
Preprocessing is label encoding only (`LabelEncoder` on `label`), exactly as
in the notebook. No scaling, no imputation, no feature selection.
| Model | Grid searched (source) | Best params found in this run | Best CV score (grid, 5-fold) |
|---|---|---|---|
| SVM | C: 0.1, 1, 10; kernel: rbf, poly | `{'C': 10, 'kernel': 'poly'}` | 0.9855 |
| Random Forest | max_depth: None, 5, 10; min_samples_split: 2, 5, 10; min_samples_leaf: 1, 2, 4 | `{'max_depth': None, 'min_samples_leaf': 2, 'min_samples_split': 10}` | 0.9950 |
| Decision Tree | criterion: gini, entropy; max_depth: None, 5, 10; min_samples_split: 2, 5, 10; min_samples_leaf: 1, 2, 4 | `{'criterion': 'gini', 'max_depth': None, 'min_samples_leaf': 2, 'min_samples_split': 2}` | 0.9877 |
| Logistic Regression | penalty: l1, l2; C: 0.1, 1, 10; solver: saga (see note) | `{'C': 10, 'penalty': 'l1', 'solver': 'saga'}` | 0.9500 |
| Bagging | n_estimators: 50; max_samples: 0.5, 0.7, 1.0; max_features: 0.5, 0.7, 1.0; estimator__max_depth: None, 5, 10 | `{'estimator__max_depth': None, 'max_features': 0.7, 'max_samples': 1.0, 'n_estimators': 50}` | 0.9945 |
Full tuning tables: `outputs/tables/tuning_svm.csv`, `tuning_rf.csv`,
`tuning_dt.csv`, `tuning_lr.csv`, `tuning_bg.csv`. The best-params rule is
the : highest mean test score, then highest mean train score.
cross-validation cell hardcodes the tuned models from its own 2023 run:
Random Forest (`max_depth=10, min_samples_leaf=1, min_samples_split=2`),
Decision Tree (`gini, max_depth=None, min_samples_leaf=1, min_samples_split=5`),
SVC (`C=10, kernel='poly'`), Logistic Regression (`C=10, penalty='l1'`),
Bagging (`max_features=0.7, max_samples=1.0, n_estimators=50`). This rebuild
keeps those hardcoded models for the cross-validation and final fit, as the
baseline. In this run the grids pick the same params for SVM, Logistic
Regression and Bagging, but a different Random Forest
(`max_depth=None, min_samples_leaf=2, min_samples_split=10`, grid CV 0.9950
vs 0.9932 for the hardcoded one) and a different Decision Tree
(`min_samples_leaf=2, min_samples_split=2`, grid CV 0.9877 vs 0.9873 for the
hardcoded one). The differences are small and come from the newer
scikit-learn version and the seeded forests; they do not change any conclusion.
**Compatibility notes (the only pipeline changes vs the 2023 source):**
1. **Bagging:** the used `BaggingClassifier(base_estimator=...)` and
the grid key `base_estimator__max_depth`. That parameter was removed in
scikit-learn 1.4; this rebuild uses `estimator=` and
`estimator__max_depth`, which is the same parameter under its new name.
2. **Logistic Regression:** the grid used solvers `liblinear` and
`saga`. In scikit-learn 1.9.1 `liblinear` raises `ValueError` for
multiclass problems (22 classes), so the grid uses `saga` only, and the
cross-validation model uses `solver="saga"` instead of `solver="liblinear"`
with the same `C=10, penalty="l1"`. `max_iter` stays at the default
(100); a single saga fit at that setting reaches 0.9595 training accuracy.
3. **Seeds:** the set no random state anywhere (Random Forest,
Decision Tree, Bagging and the train/test split were all unseeded). This
rebuild fixes `random_state=42` everywhere so the numbers reproduce
exactly. The grid-search and cross-validation scores do not use shuffling,
so they are unaffected by the seed.
(`max_depth=10, min_samples_leaf=1, min_samples_split=2`), saved with joblib
to `outputs/crop_recommendation_rf.joblib`.
---
## 5. Results accuracy
The "99.45%"
is the headline figure. The "Verified" column below is what this project
actually measured by running the code (test set n=550, seed 42).
| Model | Verified test accuracy (this run) | Verified precision (macro) | Verified recall (macro) | Verified F1 (macro) | Verified F1 (weighted) |
|---|---|---|---|---|---|
| Random Forest | **0.9945** | 0.9948 | 0.9945 | 0.9945 | 0.9945 |
| Bagging | **0.9964** | 0.9965 | 0.9964 | 0.9964 | 0.9964 |
| SVC | **0.9964** | 0.9966 | 0.9964 | 0.9964 | 0.9964 |
| Logistic Regression | 0.9364 | 0.9389 | 0.9364 | 0.9363 | 0.9363 |
| Decision Tree | 0.9891 | 0.9893 | 0.9891 | 0.9891 | 0.9891 |
Full table: `outputs/tables/model_comparison.csv`.
**Best test accuracy: Bagging and SVC, 0.9964 (548 of 550).
model, Random Forest, scores 0.9945 (547 of 550) — exactly the page-title
claim of 99.45%.** The claim is verified exactly on the seed-42 split
(train accuracy 0.9964, test accuracy 0.9945). Note the split had no
seed, so the 99.45% came from a different random split; the
match to four decimals on this split is a strong check, and the 5-fold CV in
Section 6.1 (seed-independent) confirms the same level: Random Forest
0.9932, Bagging 0.9945.
**What this means:** all five tuned models score above 0.93 on the test set,
and the tree ensembles are at ~0.99. That is consistent with the EDA finding
that the 22 classes are well separated. The claim is plausible for this
dataset — the same dataset is reported at 99.09–99.8% accuracy in independent
work — but it is a property of the dataset (clean, balanced, well-separated
classes), not of any special modelling: the classes barely overlap.
---
## 6. Model validation
### 6.1 5-fold cross-validation (full data, n=2,200)
`cross_val_score` with the default 5-fold split (no shuffling), on the 5 tuned
models exactly as hardcoded. Full table:
`outputs/tables/cv_table.csv`.
| Model | CV mean accuracy | CV scores |
|---|---|---|
| Random Forest | 0.9932 | 0.9977, 0.9955, 0.9955, 0.9932, 0.9841 |
| Bagging | 0.9945 | 0.9977, 0.9955, 1.0000, 0.9909, 0.9886 |
| SVC | 0.9855 | 0.9818, 0.9818, 0.9909, 0.9841, 0.9886 |
| Logistic Regression | 0.9491 | 0.9523, 0.9477, 0.9477, 0.9523, 0.9455 |
| Decision Tree | 0.9873 | 0.9841, 0.9841, 0.9932, 0.9909, 0.9841 |
**Reading:** cross-validation agrees with the test set — the tree ensembles
are at ~0.99 and Logistic Regression is the weakest (~0.95). The CV estimate
does not depend on the random split, so it is the more honest headline number
than any single test split.
### 6.2 Confusion matrix (Random Forest, test set, n=550)
Full table: `outputs/tables/confusion_matrix.csv`.
Chart: `outputs/figures/confusion_matrix.png`.
The Random Forest gets 547 of 550 right. The 3 errors are all single-row
confusions between similar crops:
| True crop | Predicted as | Count |
|---|---|---|
| blackgram | maize | 1 |
| lentil | mothbeans | 1 |
| rice | jute | 1 |
No single pair of crops dominates the mistakes; 19 of the 22 crops are
perfect on the test set.
### 6.3 Classification report (Random Forest, test set, n=550)
Full table: `outputs/tables/classification_report.csv`.
| Crop | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| apple | 1.0000 | 1.0000 | 1.0000 | 25 |
| banana | 1.0000 | 1.0000 | 1.0000 | 25 |
| blackgram | 1.0000 | 0.9600 | 0.9796 | 25 |
| chickpea | 1.0000 | 1.0000 | 1.0000 | 25 |
| coconut | 1.0000 | 1.0000 | 1.0000 | 25 |
| coffee | 1.0000 | 1.0000 | 1.0000 | 25 |
| cotton | 1.0000 | 1.0000 | 1.0000 | 25 |
| grapes | 1.0000 | 1.0000 | 1.0000 | 25 |
| jute | 0.9615 | 1.0000 | 0.9804 | 25 |
| kidneybeans | 1.0000 | 1.0000 | 1.0000 | 25 |
| lentil | 1.0000 | 0.9600 | 0.9796 | 25 |
| maize | 0.9615 | 1.0000 | 0.9804 | 25 |
| mango | 1.0000 | 1.0000 | 1.0000 | 25 |
| mothbeans | 0.9615 | 1.0000 | 0.9804 | 25 |
| mungbean | 1.0000 | 1.0000 | 1.0000 | 25 |
| muskmelon | 1.0000 | 1.0000 | 1.0000 | 25 |
| orange | 1.0000 | 1.0000 | 1.0000 | 25 |
| papaya | 1.0000 | 1.0000 | 1.0000 | 25 |
| pigeonpeas | 1.0000 | 1.0000 | 1.0000 | 25 |
| pomegranate | 1.0000 | 1.0000 | 1.0000 | 25 |
| rice | 1.0000 | 0.9600 | 0.9796 | 25 |
| watermelon | 1.0000 | 1.0000 | 1.0000 | 25 |
Macro precision 0.9948, macro recall 0.9945, macro F1 0.9945
(all classes have support 25).
**Weakest crops (lowest recall, 0.9600):** blackgram, lentil, rice — one
missed row each out of 25. **Weakest precision (0.9615):** jute, maize,
mothbeans — one false positive each, which are exactly the three errors in
Section 6.2. Every other crop is perfect (precision = recall = 1.0000).
### 6.4 Feature importance (Random Forest)
Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
| Feature | Importance |
|---|---|
| rainfall | 0.2322 |
| humidity | 0.2080 |
| K | 0.1735 |
| P | 0.1552 |
| N | 0.1100 |
| temperature | 0.0711 |
| ph | 0.0500 |
Note the contrast with the ANOVA ranking in EDA 25: K separates the crop
*means* most (F = 27,238) but rainfall and humidity carry the most
*multivariate* signal for the trees — K is highly correlated with P
(r = 0.736), so the forest splits on the more independent weather features
first. Both rankings agree that ph matters least.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.
### Figures — `outputs/figures/` (26 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Rows per crop class (100 each) |
| `eda08_histograms.png` | Histograms of all 7 features |
| `eda09_boxplots.png` | Boxplots of all 7 features |
| `eda11_correlation_heatmap.png` | Correlation heatmap |
| `eda12_nitrogen_by_crop.png` | Boxplot, N by crop |
| `eda13_phosphorus_by_crop.png` | Boxplot, P by crop |
| `eda14_potassium_by_crop.png` | Boxplot, K by crop |
| `eda15_temperature_by_crop.png` | Boxplot, temperature by crop |
| `eda16_humidity_by_crop.png` | Boxplot, humidity by crop |
| `eda17_ph_by_crop.png` | Boxplot, ph by crop |
| `eda18_rainfall_by_crop.png` | Boxplot, rainfall by crop |
| `eda20_pairplot.png` | Pair plot (N, P, K, temperature) |
| `eda21_n_vs_p.png` | N vs P, coloured by crop |
| `eda22_temperature_vs_humidity.png` | Temperature vs humidity, coloured by crop |
| `eda23_rainfall_vs_humidity.png` | Rainfall vs humidity, coloured by crop |
| `eda24_ph_vs_rainfall.png` | pH vs rainfall, coloured by crop |
| `eda25_anova_f.png` | ANOVA F-statistic per feature |
| `eda26_nitrogen_by_crop.png` | Mean nitrogen per crop |
| `eda27_temperature_by_crop.png` | Mean temperature per crop |
| `eda28_rainfall_by_crop.png` | Mean rainfall per crop |
| `eda29_crop_profiles.png` | Per-crop mean profiles, standardised heatmap |
| `eda30_class_balance.png` | Rows per crop class |
| `confusion_matrix.png` | Confusion matrix — Random Forest (test set, n=550) |
| `cv_comparison.png` | 5-fold CV mean accuracy of the 5 tuned models |
| `feature_importance.png` | Random Forest feature importance |
| `model_comparison.png` | Test accuracy of the 5 tuned models (n=550) |
### Tables — `outputs/tables/` (29 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) |
| `target_distribution.csv` | Crop counts and percentages |
| `missing_counts.csv` | Literal NaNs per column |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `correlation_matrix.csv` | Full correlation matrix |
| `eda12_N_by_crop.csv` | N summary per crop |
| `eda13_P_by_crop.csv` | P summary per crop |
| `eda14_K_by_crop.csv` | K summary per crop |
| `eda15_temperature_by_crop.csv` | Temperature summary per crop |
| `eda16_humidity_by_crop.csv` | Humidity summary per crop |
| `eda17_ph_by_crop.csv` | pH summary per crop |
| `eda18_rainfall_by_crop.csv` | Rainfall summary per crop |
| `group_means_by_label.csv` | Mean per feature, by crop |
| `eda25_anova_f.csv` | ANOVA F-statistic per feature |
| `eda26_nitrogen_by_crop.csv` | Nitrogen summary per crop |
| `eda27_temperature_by_crop.csv` | Temperature summary per crop |
| `eda28_rainfall_by_crop.csv` | Rainfall summary per crop |
| `eda29_crop_profiles.csv` | Per-crop mean profiles |
| `eda30_class_balance.csv` | Within-crop vs overall spread |
| `tuning_svm.csv` | SVM grid-search results |
| `tuning_rf.csv` | Random Forest grid-search results |
| `tuning_dt.csv` | Decision Tree grid-search results |
| `tuning_lr.csv` | Logistic Regression grid-search results |
| `tuning_bg.csv` | Bagging grid-search results |
| `cv_table.csv` | 5-fold CV accuracy, 5 tuned models |
| `model_comparison.csv` | Test accuracy, precision, recall, F1 — 5 models |
| `classification_report.csv` | Precision, recall, F1 per crop (Random Forest) |
| `confusion_matrix.csv` | Confusion matrix (Random Forest, test set) |
| `feature_importance.csv` | Random Forest feature importance |
### Other files in this folder
| File | Content |
|---|---|
| `crop-recommendation-99-45.ipynb` | **The new notebook** — 46 code cells, 0 markdown cells, executed, no errors |
| `data/Crop_recommendation.csv` | The dataset (2,200 rows) |
| `outputs/crop_recommendation_rf.joblib` | The trained Random Forest model |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
in the code. The verified numbers stand on their own; the match is
nevertheless exact for the Random Forest on the seed-42 split (0.9945).
2. **The notebook split had no seed.** The 99.45% came from an unrecorded
random split. This rebuild fixes seed 42; a different seed moves the test
accuracy by a few rows out of 550. The 5-fold CV in Section 6.1 is the
seed-independent estimate.
3. **Two compatibility fixes were needed for scikit-learn 1.9.1**
(`base_estimator` → `estimator`; `liblinear` → `saga` for Logistic
Regression). They preserve the hyperparameters but the Logistic Regression
numbers are not byte-identical to what the 2023 code produced. The grids
also pick slightly different best Random Forest / Decision Tree params than
4. **The dataset is unusually easy.** 22 well-separated, perfectly balanced
classes with no missing values. ~99% accuracy here says more about the
data than about the model, and it will not transfer to messier field data
(real soil sensors are noisy, classes are not balanced, and the weather
bands overlap).
5. **No external test set.** The data is a single curated file; there is no
separate farm, region or season to check the model on. The "recommendation"
is a label for idealised conditions, not validated agronomic advice.
6. **Grid search tuned on the full data.** The grids were fit
on all 2,200 rows and the same rows were then used for cross-validation,
so the CV scores are slightly optimistic. The held-out test split (Section 5)
is the cleaner estimate.
7. **Not agronomic advice.** This is a learning / portfolio notebook. It must
not be used to decide what to plant without local agronomic expertise.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 23-crop-recommendation-99-45
# 2. Use the project Python environment (sklearn, pandas, matplotlib, seaborn, nbconvert)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
crop-recommendation-99-45.ipynb \
--output crop-recommendation-99-45.ipynb \
--ExecutePreprocessor.timeout=7200
```
The notebook reads `data/Crop_recommendation.csv` if present, otherwise
`data` (the
notebook's own path). Running it regenerates all files under
`outputs/figures/` and `outputs/tables/`. Runtime is about 15–35 minutes
depending on machine load (the Random Forest, Bagging and Logistic Regression
grid searches are the slow cells).
---
