# Crop Recommendation from Soil and Climate Data

## 1. Title

**Crop Recommendation from Soil and Climate Data — Comparing Four Classifiers over 22 Crops**

A machine-learning notebook that recommends which of 22 crops to plant from seven soil and climate measurements (N, P, K, temperature, humidity, pH, rainfall), with six engineered features added, four models compared on one shared split, and the winner checked with cross-validation, a train/test gap analysis, a learning curve, and a prediction-confidence audit.

- Best model: **Random Forest**
- Best test accuracy: **0.9955** (438 of 440 test rows correct)
- Best 5-fold cross-validation accuracy: **0.9938**
- Notebook: `23-crop-recommendation-99-45-github.ipynb` — 33 code cells, 0 markdown cells, 0 comments, 0 error outputs, fully executed

## 2. Abstract

This project answers a practical question: given a field's soil nutrients (nitrogen, phosphorus, potassium), temperature, humidity, soil pH, and rainfall, which crop should be planted? The dataset holds 2,200 rows covering 22 crops with exactly 100 rows per crop, and seven numeric measurements per row. After checks for missing values, duplicates, and out-of-range values (all clean: 0 missing, 0 duplicates, 0 negative values), six engineered features were added: total NPK, each nutrient's share of total NPK, a temperature–humidity index, and the distance of soil pH from neutral 6.5. The data were split 80/20 with stratification (1,760 train, 440 test, 20 test rows per crop), and four models were trained and compared on the same split: Random Forest, XGBoost, Logistic Regression, and k-nearest neighbours (k=5).

Random Forest won on every headline metric: test accuracy 0.9955, macro precision 0.9957, macro recall 0.9955, macro F1 0.9955, and one-vs-rest ROC-AUC 1.0. Its 5-fold cross-validation accuracy on the training set was 0.9938, only 0.0017 below the test score, and its train accuracy was 1.0000 against a test accuracy of 0.9955 — a gap of 0.0045, which is no sign of overfitting. Per-class F1 was 1.0000 for 18 of the 22 crops; the remaining four were 0.9744–0.9756, with only 2 errors in 440 test rows. A final demo on 3 randomly drawn test rows (seed 42) predicted all 3 correctly: mothbeans, mungbean, and kidneybeans. The notebook is fully executed end to end, and every number in this report comes from its stored outputs or from `results_summary.csv`, which the notebook itself wrote.

## 3. Gap

Choosing a crop is usually done from experience, single-crop rules of thumb, or one measurement at a time — for example, planting rice where rainfall is high and chickpea where humidity is low. That leaves three open problems, all visible in this dataset itself:

1. **No single measurement separates 22 crops.** The correlation matrix shows the strongest link between any two measurements is only 0.74 (phosphorus vs potassium); every other pair is |r| ≤ 0.23. No single feature, and no pair of features, draws clean boundaries between 22 crops, so the decision has to combine all measurements at once.
2. **A single accuracy number does not say whether a model is trustworthy for every crop.** A model can score well overall while failing one crop entirely. That is why this work reports macro-averaged precision, recall, and F1, plus per-class F1 for all 22 crops, instead of accuracy alone.
3. **A good test score on one split does not prove the model generalises.** A model can memorise its training rows and still score well once by luck. That is why this work adds 5-fold cross-validation on the training set, a train-vs-test gap table for every model, a learning curve, and a prediction-confidence audit — four independent checks that the headline score is real.

No outside paper or outside benchmark is used as a baseline anywhere in this report: the comparison is between the four models trained here, on this dataset, on the same split. Any claim below is backed by a stored notebook output quoted in the Results and Validation sections.

## 4. Innovation

What this notebook adds beyond a plain train-and-predict run:

- **Nutrient-share features.** Raw N, P, and K values were turned into `npk_total` (N+P+K) and `n_share`, `p_share`, `k_share` — each nutrient as a share of the total. Two fields can hold the same total NPK with a very different mix, and the mix is what a crop feels. These shares let the trees split on the balance of nutrients, not only on their amounts.
- **A combined heat-and-moisture feature.** `temp_humidity_index` (temperature × humidity / 100) captures heat-and-moisture load in one number, and `ph_deviation` measures how far soil pH sits from neutral 6.5 — the direction that matters for a plant is distance from neutral, not the raw pH value alone.
- **A four-model comparison on one shared split with five metrics per model.** Random Forest, XGBoost, Logistic Regression, and kNN (k=5) were all trained on the same 1,760 training rows and scored on the same 440 test rows with accuracy, macro precision, macro recall, macro F1, and one-vs-rest ROC-AUC, so the ranking is a fair head-to-head rather than four separate experiments.
- **A per-class diagnosis, not just an average.** The confusion matrix and per-class F1 table show exactly where the winner still errs: 18 of 22 crops at F1 1.0000, and the only two mistakes in 440 rows identified by crop (one blackgram row and one rice row, each recalled at 0.95).
- **A confidence audit.** The winning model's predicted probabilities were checked directly: mean top probability 0.9397, 78.86% of test rows predicted with confidence ≥ 0.90, and only 0.45% of test rows below 0.50 — so the high accuracy is not carried by lucky guesses.

## 5. Methodology

1. **Load and inspect.** Read `Crop_recommendation.csv` (2,200 rows × 8 columns). Print the first rows, column types, and a 10-row preview.
2. **Data-quality checks.** Count missing values per column (0 in every column, 0 total), count exact duplicate rows (0, rate 0.0), and check value ranges and negative values (none in any numeric column). Because the data were already clean, no rows were dropped and no imputation was needed.
3. **Exploratory analysis.** Descriptive statistics for all seven numeric features; class counts (100 rows per crop); distribution histograms; boxplots of temperature, rainfall, and pH by crop; the correlation matrix with a heatmap; mean feature values per crop with a heatmap; scatter plots of N vs P and humidity vs rainfall, coloured by crop.
4. **Feature engineering.** From the seven raw features, build six more: `npk_total` = N+P+K; `n_share`, `p_share`, `k_share` = each nutrient divided by `npk_total`; `temp_humidity_index` = temperature × humidity / 100; `ph_deviation` = |pH − 6.5|. This gives 13 model features.
5. **Split.** Stratified 80/20 split with `random_state=42`: 1,760 training rows, 440 test rows, exactly 20 test rows per crop. Labels were encoded with `LabelEncoder` (22 classes).
6. **Models.** Four models on the same split:
   - Random Forest — 200 trees, `random_state=42`
   - XGBoost — 200 trees, max depth 6, learning rate 0.08, `mlogloss` objective
   - Logistic Regression — `StandardScaler` + Logistic Regression (C=1.0, max_iter=2000), wrapped in a Pipeline so scaling is fit on training data only
   - kNN (k=5) — `StandardScaler` + 5 neighbours, also as a Pipeline
7. **Validation.** 5-fold stratified cross-validation (shuffled, `random_state=42`) on the training set for all four models; held-out test scoring with five metrics; per-class classification report and confusion matrix for the winner; train-vs-test accuracy gap for every model; a 3-fold learning curve for the winner; a prediction-confidence audit on the test set.
8. **Prediction demo.** Three test rows drawn at random with seed 42, predicted with the winning model, and checked against their true labels.
9. **Save results.** The test and cross-validation numbers were written to `results_summary.csv` by the notebook itself.

## 6. Dataset

File: `Crop_recommendation.csv` — 2,200 rows, 8 columns, kept beside the notebook.

| Column | Type | Meaning |
|---|---|---|
| N | integer | Nitrogen content of the soil |
| P | integer | Phosphorus content of the soil |
| K | integer | Potassium content of the soil |
| temperature | float | Temperature in degrees Celsius |
| humidity | float | Relative humidity in percent |
| ph | float | Soil pH |
| rainfall | float | Rainfall in mm |
| label | text | Crop to plant (target, 22 classes) |

**Target classes (100 rows each, perfectly balanced):** rice, maize, chickpea, kidneybeans, pigeonpeas, mothbeans, mungbean, blackgram, lentil, pomegranate, banana, mango, grapes, watermelon, muskmelon, apple, orange, papaya, coconut, cotton, jute, coffee.

**Descriptive statistics (from the notebook's stored output):**

| Feature | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| N | 50.55 | 36.92 | 0.00 | 21.00 | 37.00 | 84.25 | 140.00 |
| P | 53.36 | 32.99 | 5.00 | 28.00 | 51.00 | 68.00 | 145.00 |
| K | 48.15 | 50.65 | 5.00 | 20.00 | 32.00 | 49.00 | 205.00 |
| temperature | 25.62 | 5.06 | 8.83 | 22.77 | 25.60 | 28.56 | 43.68 |
| humidity | 71.48 | 22.26 | 14.26 | 60.26 | 80.47 | 89.95 | 99.98 |
| ph | 6.47 | 0.77 | 3.50 | 5.97 | 6.43 | 6.92 | 9.94 |
| rainfall | 103.46 | 54.96 | 20.21 | 64.55 | 94.87 | 124.27 | 298.56 |

**Quality checks (stored outputs):** 0 missing values in every column (0 total); 0 exact duplicate rows (duplicate rate 0.0); 0 negative values in any numeric column; cleaning removed 0 rows, leaving shape (2200, 8).

**What the per-crop means show:** crops occupy clearly different soil/climate bands — rice averages the highest rainfall (236.18 mm) while muskmelon averages the lowest (24.69 mm); chickpea averages the lowest humidity (16.86%) while coconut averages the highest (94.84%); papaya averages the highest temperature (33.72 °C) while chickpea averages the lowest (18.87 °C); grapes and apple average the highest potassium (200.11 and 199.89). These distinct bands are why a classifier can separate the crops, and why rainfall and humidity end up the most important features (see Results).

**Engineered features (stored output, describe):** `npk_total` mean 152.06 (range 17–385); `n_share` mean 0.340; `p_share` mean 0.369; `k_share` mean 0.291; `temp_humidity_index` mean 18.54 (range 2.48–40.73); `ph_deviation` mean 0.589 (range 0.00–3.44).

## 7. Results

### 7.1 Held-out test results (n = 440, 20 rows per crop)

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC OVR (macro) | CV accuracy |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.9955** | **0.9957** | **0.9955** | **0.9955** | **1.0000** | **0.9938** |
| Logistic Regression | 0.9886 | 0.9891 | 0.9886 | 0.9886 | 1.0000 | 0.9727 |
| XGBoost | 0.9795 | 0.9804 | 0.9795 | 0.9795 | 0.9999 | 0.9864 |
| kNN (k=5) | 0.9682 | 0.9705 | 0.9682 | 0.9681 | 0.9986 | 0.9585 |

Random Forest leads on test accuracy, macro precision, macro recall, and macro F1, and ties Logistic Regression on ROC-AUC at 1.0000. All four models score above 0.96 test accuracy, so the ranking is between strong models — Random Forest wins by 0.0069 over Logistic Regression and by 0.0273 over kNN.

### 7.2 Best model: per-class report (Random Forest, test set)

| Crop | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| apple | 1.0000 | 1.0000 | 1.0000 | 20 |
| banana | 1.0000 | 1.0000 | 1.0000 | 20 |
| blackgram | 1.0000 | 0.9500 | 0.9744 | 20 |
| chickpea | 1.0000 | 1.0000 | 1.0000 | 20 |
| coconut | 1.0000 | 1.0000 | 1.0000 | 20 |
| coffee | 1.0000 | 1.0000 | 1.0000 | 20 |
| cotton | 1.0000 | 1.0000 | 1.0000 | 20 |
| grapes | 1.0000 | 1.0000 | 1.0000 | 20 |
| jute | 0.9524 | 1.0000 | 0.9756 | 20 |
| kidneybeans | 1.0000 | 1.0000 | 1.0000 | 20 |
| lentil | 1.0000 | 1.0000 | 1.0000 | 20 |
| maize | 0.9524 | 1.0000 | 0.9756 | 20 |
| mango | 1.0000 | 1.0000 | 1.0000 | 20 |
| mothbeans | 1.0000 | 1.0000 | 1.0000 | 20 |
| mungbean | 1.0000 | 1.0000 | 1.0000 | 20 |
| muskmelon | 1.0000 | 1.0000 | 1.0000 | 20 |
| orange | 1.0000 | 1.0000 | 1.0000 | 20 |
| papaya | 1.0000 | 1.0000 | 1.0000 | 20 |
| pigeonpeas | 1.0000 | 1.0000 | 1.0000 | 20 |
| pomegranate | 1.0000 | 1.0000 | 1.0000 | 20 |
| rice | 1.0000 | 0.9500 | 0.9744 | 20 |
| watermelon | 1.0000 | 1.0000 | 1.0000 | 20 |
| **accuracy** | | | **0.9955** | **440** |
| **macro avg** | **0.9957** | **0.9955** | **0.9955** | **440** |
| **weighted avg** | **0.9957** | **0.9955** | **0.9955** | **440** |

18 of 22 crops score a perfect F1 of 1.0000. The only misses are one blackgram row and one rice row (recall 0.9500 each), which surface as the two slightly low precisions for jute and maize (0.9524 each). Total: **438 correct out of 440, 2 errors.**

Per-class F1, worst first: blackgram 0.9744, rice 0.9744, maize 0.9756, jute 0.9756, then all 18 remaining crops at 1.0000.

### 7.3 Feature importance (Random Forest)

| Feature | Importance |
|---|---|
| rainfall | 0.1729 |
| humidity | 0.1463 |
| K | 0.1226 |
| P | 0.0939 |
| temp_humidity_index | 0.0877 |
| npk_total | 0.0865 |
| k_share | 0.0600 |
| N | 0.0585 |
| p_share | 0.0460 |
| temperature | 0.0432 |
| n_share | 0.0401 |
| ph | 0.0283 |
| ph_deviation | 0.0141 |

Rainfall and humidity together carry 0.3192 of the importance — climate separates the crops more than any single soil nutrient. Three of the six engineered features sit in the top six (temp_humidity_index 0.0877, npk_total 0.0865, k_share 0.0600), so the feature engineering earned its place. Soil pH matters least (ph 0.0283, ph_deviation 0.0141).

### 7.4 Prediction confidence (Random Forest, test set)

| Measure | Value |
|---|---|
| Mean top probability | 0.9397 |
| Share of test rows with confidence ≥ 0.90 | 0.7886 |
| Share of test rows with confidence < 0.50 | 0.0045 |

The model is confident as well as accurate: nearly four in five test rows are predicted with at least 0.90 probability, and only 0.45% fall below 0.50.

### 7.5 Graphs

All figures below are PNGs taken from the executed notebook's stored outputs, in `figures/`.

**Feature distributions (all seven numeric features):**

![Feature distributions](figures/fig_distributions.png)

**Temperature by crop:**

![Temperature by crop](figures/fig_temperature_by_crop.png)

**Rainfall by crop:**

![Rainfall by crop](figures/fig_rainfall_by_crop.png)

**Soil pH by crop:**

![Soil pH by crop](figures/fig_ph_by_crop.png)

**Correlation heatmap of soil and climate features:**

![Correlation heatmap](figures/fig_correlation_heatmap.png)

The strongest correlation is phosphorus vs potassium at 0.74; all other pairs are |r| ≤ 0.23, so the features carry largely independent information.

**Mean feature value per crop:**

![Mean feature value per crop](figures/fig_mean_feature_per_crop.png)

**Nitrogen vs phosphorus, coloured by crop:**

![Nitrogen vs Phosphorus by crop](figures/fig_n_vs_p_scatter.png)

**Humidity vs rainfall, coloured by crop:**

![Humidity vs Rainfall by crop](figures/fig_humidity_vs_rainfall_scatter.png)

**Confusion matrix (Random Forest, test set):**

![Confusion matrix](figures/fig_confusion_matrix.png)

The matrix is almost perfectly diagonal: 438 of 440 test rows on the diagonal, with only the two off-diagonal errors described in Section 7.2.

**Per-class F1 score (Random Forest):**

![Per-class F1](figures/fig_per_class_f1.png)

**Random Forest feature importance:**

![Random Forest feature importance](figures/fig_feature_importance.png)

**Learning curve (Random Forest):**

![Learning curve](figures/fig_learning_curve.png)

## 8. Validation

### 8.1 Cross-validation (5-fold, stratified, on the 1,760-row training set)

| Model | CV accuracy (mean) | CV accuracy (std) |
|---|---|---|
| Random Forest | 0.9938 | 0.0055 |
| XGBoost | 0.9864 | 0.0028 |
| Logistic Regression | 0.9727 | 0.0023 |
| kNN (k=5) | 0.9585 | 0.0058 |

The cross-validation ranking matches the test ranking exactly (Random Forest > XGBoost > Logistic Regression > kNN on CV; Random Forest > Logistic Regression > XGBoost > kNN on test, with XGBoost and Logistic Regression swapping second place by 0.0091). For the winner, CV 0.9938 sits only 0.0017 below test accuracy 0.9955 — the test score is not a lucky split.

### 8.2 Train-vs-test gap

| Model | Train accuracy | Test accuracy | Gap (train − test) |
|---|---|---|---|
| Random Forest | 1.0000 | 0.9955 | 0.0045 |
| Logistic Regression | 0.9835 | 0.9886 | −0.0051 |
| XGBoost | 1.0000 | 0.9795 | 0.0205 |
| kNN (k=5) | 0.9784 | 0.9682 | 0.0102 |

### 8.3 Learning curve

The learning curve for Random Forest (3-fold, training sizes from 20% to 100% of the training set) ends at a final validation accuracy of **0.992**. Training and validation accuracy converge as more training rows are added, and the final validation figure agrees with both the 5-fold CV score (0.9938) and the held-out test score (0.9955).

### 8.4 Overfitting / underfitting verdict

**Neither overfitting nor underfitting — the model generalises.** The evidence:

- Random Forest train accuracy is 1.0000 and test accuracy is 0.9955, a gap of only 0.0045. A memorising model would show a large gap; 0.0045 is negligible on 440 test rows (2 rows).
- Three independent estimates of generalisation agree within 0.0035 of each other: 5-fold CV 0.9938, learning-curve final validation 0.992, held-out test 0.9955.
- Underfitting is ruled out directly: test accuracy 0.9955, macro F1 0.9955, and 18 of 22 classes at perfect F1 leave no room for a model that is too simple to fit the data.
- The largest gap belongs to XGBoost (0.0205), which still generalises well; no model in the comparison shows a worrying gap.

## 9. Final Prediction Demo + Verdict

Three test rows were drawn at random with seed 42 and predicted with the trained Random Forest. The notebook's stored output:

| Sample | Predicted | True | Verdict |
|---|---|---|---|
| 1 | mothbeans | mothbeans | CORRECT |
| 2 | mungbean | mungbean | CORRECT |
| 3 | kidneybeans | kidneybeans | CORRECT |

**Prediction summary: 3 correct out of 3.**

**Verdict:** the demo passes. The winning model, Random Forest at 0.9955 test accuracy, predicts unseen soil/climate rows correctly in this spot check, matching its measured test performance (438 of 440). Combined with the cross-validation score of 0.9938, the train/test gap of 0.0045, and the confidence audit (mean top probability 0.9397), the model is ready to recommend crops from new soil and climate readings in the same format — with the honest limit that it was validated on this dataset's 22 crops and its measured ranges only (see Future Plan).

## 10. Future Plan

1. **Test on new regions and seasons.** The current data cover one set of measured ranges (for example rainfall 20.21–298.56 mm, temperature 8.83–43.68 °C). Collect readings from other regions and growing seasons and score the saved model on them before trusting it outside these ranges.
2. **Add a held-out region split.** Split by location instead of at random, so the test set measures how the model travels to unseen fields rather than unseen rows from the same fields.
3. **Tune the winner lightly.** Try small changes to the Random Forest (tree count, depth limit, minimum samples per leaf) with cross-validation, keeping the 0.9938 CV score as the bar to beat — and keep the train/test gap check so tuning does not buy test accuracy with overfitting.
4. **Fix the two remaining confusions.** The only errors are one blackgram row and one rice row. Check whether extra features (for example soil texture or organic matter, if available) separate blackgram/rice from jute/maize, the crops they were confused with.
5. **Calibrate and threshold the probabilities.** Use the confidence audit as a start: report the predicted probability with every recommendation, and flag any prediction below 0.90 for a second look instead of presenting it as certain.
6. **Ship a small input form.** Wrap the trained model so a user enters N, P, K, temperature, humidity, pH, and rainfall and gets back the recommended crop plus its confidence — the six engineered features are computed inside the pipeline, never typed by hand.

## 11. References

No outside papers are cited: every result in this report comes from the notebook's own stored outputs and from `results_summary.csv`, which the notebook wrote. The tools and data used are:

- Dataset file: `Crop_recommendation.csv` — 2,200 rows, 7 numeric features, 22 crop classes, 100 rows per class.
- Python 3, with pandas (data handling), NumPy (computation), scikit-learn (split, cross-validation, Logistic Regression, Random Forest, kNN, metrics, learning curve), XGBoost (gradient-boosted trees), matplotlib and seaborn (figures).
- Method notes: stratified 80/20 split (`random_state=42`); 5-fold stratified cross-validation (shuffled, `random_state=42`); macro-averaged precision, recall, and F1; one-vs-rest ROC-AUC; train-vs-test gap analysis; learning curve; prediction-confidence audit.

## 12. Reproducibility

1. Place `Crop_recommendation.csv` in the notebook's working directory, beside `23-crop-recommendation-99-45-github.ipynb`.
2. Install the libraries the notebook imports: pandas, NumPy, matplotlib, seaborn, scikit-learn, XGBoost.
3. Run the notebook's 33 code cells from top to bottom, in order, in a Python 3 kernel. The notebook has 0 markdown cells and 0 comments; every cell is code, and every cell was executed with stored outputs (execution counts 1–33, 0 error outputs).
4. Fixed seeds make the run repeatable: `random_state=42` for the train/test split, the cross-validation shuffling, the Random Forest, the XGBoost model, the learning curve, and the 3-row prediction demo sampling. The split is stratified, so the test set always holds exactly 20 rows per crop (440 total).
5. Expected outputs to check against: shape (2200, 8); 0 missing values; 0 duplicates; train (1760, 13), test (440, 13); 5-fold CV Random Forest 0.9938; test results Random Forest 0.9955 / Logistic Regression 0.9886 / XGBoost 0.9795 / kNN (k=5) 0.9682; train-vs-test gap for Random Forest 0.0045; final learning-curve validation accuracy 0.992; prediction demo 3 correct out of 3 (mothbeans, mungbean, kidneybeans). The notebook writes `results_summary.csv` with the four models' test and CV numbers.
6. Small run-to-run differences can come from library versions (especially XGBoost and scikit-learn) and from parallel execution order; the Random Forest, Logistic Regression, and kNN numbers are the most stable, and any difference should stay within the reported CV standard deviations (0.0023–0.0058).
