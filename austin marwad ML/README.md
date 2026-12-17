# ML Capstone Project

Individual capstone covering one project at each level.

| Level | Project | Folder |
|-------|---------|--------|
| Basic | Number guessing game (with binary-search analysis and unit tests) | `01_basic/` |
| Intermediate | SMS spam detection (Naive Bayes vs Logistic Regression vs Linear SVM on TF-IDF) | `02_intermediate/` |
| Advanced (primary) | Credit card fraud detection: time-ordered, alert-budgeted comparison of eight models | `03_advanced/` |

Thesis report: `docs/Thesis_Report.docx`. Viva preparation notes: `docs/Viva_Notes.md`.

## Setup

```bash
pip install scikit-learn pandas numpy scipy matplotlib
```

Python 3.10+ (developed with scikit-learn 1.9, pandas 3.0). Notebooks additionally need `jupyter`.

## 01_basic: Number guessing game

```bash
cd 01_basic
python number_guessing_game.py      # play
python -m unittest -q                # tests
```

The number of tries defaults to `ceil(log2(range))`, the worst case for binary search, and a test checks that binary search always wins within that budget.

## 02_intermediate: SMS spam detection

Data: the SMS Spam Collection (UCI; Almeida and Hidalgo), 5,574 messages. 403 exact duplicates are removed, leaving 5,169. File: `02_intermediate/data/sms.tsv`.

```bash
cd 02_intermediate
python spam_detection.py
```

Outputs `results.json` and `confusion_matrix.png`. The best model is chosen by 5-fold cross-validation on the training split, not on the test set.

## 03_advanced: Credit card fraud detection

**Data.** The Worldline / ULB "Credit Card Fraud Detection" dataset (Kaggle): 284,807 transactions over two days, 492 frauds, features V1-V28 (anonymised), Time and Amount. The file is about 150 MB, so it is not in the repository: download `creditcard.csv` from Kaggle and place it at `03_advanced/data/creditcard.csv`.

```bash
cd 03_advanced
python src/fraud_pipeline.py        # about 10 minutes on 2 CPU cores
python src/error_analysis.py        # which frauds are missed (about 1 minute)
```

Or run `fraud_detection.ipynb` from the `03_advanced` folder.

### Protocol
1. Rows are used as supplied (time-ordered). Chronological split about 60% / 20% / 20% (train / validation / test); boundaries move to the nearest change in `Time`, so rows from the same second are never split. Split: 170,882 / 56,964 / 56,961 rows with 360 / 57 / 75 frauds.
2. All preprocessing and model fitting use the training period only. The validation period only selects an alert cutoff (99.5th percentile of validation scores). The test period is only used for reporting.
3. Two readings of the same scores on the test period: **fixed review capacity** (top K = 285 transactions, 0.5% of the period) and **cutoff transfer** (validation cutoff applied unchanged).
4. Uncertainty: 3 seeds for stochastic models, 95% bootstrap intervals, and 4 rolling windows.

### Models
Baselines (30 raw predictors, standardised and clipped): class-weighted logistic regression (L2), Gaussian naive Bayes, Mahalanobis distance from legitimate transactions. Extensions (engineered features: V1-V28, log amount, cyclic hour): logistic regression, Isolation Forest, Random Forest, gradient boosting, and a hybrid of boosting plus anomaly features.

### Main results (test period, K = 285)

| Model | Average precision | Frauds in top 285 (of 75) | Precision@285 |
|-------|-------------------|---------------------------|---------------|
| Weighted logistic regression | 0.6943 | 64 | 22.46% |
| Gaussian naive Bayes | 0.0619 | 27 | 9.47% |
| Mahalanobis distance | 0.1311 | 39 | 13.68% |
| Logistic regression (engineered) | 0.6897 | 64 | 22.46% |
| Isolation Forest | 0.0413 | 14.7 | 5.15% |
| Random Forest | 0.8144 | 63.3 | 22.22% |
| Gradient boosting | 0.7675 | 63.0 | 22.11% |
| Hybrid (boosting + anomaly) | 0.7636 | 62.3 | 21.87% |

### Findings (including negative ones)
* Among the baselines, weighted logistic regression is clearly best.
* Random Forest orders the ranking best (highest AP), but at the 285-alert capacity it finds no more frauds than logistic regression. Bootstrap intervals on the main test period overlap heavily among the four strongest models.
* Engineered features and the anomaly-feature hybrid gave no measurable gain.
* A validation cutoff gave 160 to 306 alerts instead of the intended 285.
* Across four rolling windows a tree ensemble was best in three; logistic regression degraded in the last window.
* The same 10 frauds were missed by both logistic regression and Random Forest; they hold 30.4% of the test fraud amount, so counting frauds overstates the money recovered.

All tables and figures are written to `03_advanced/results/`. The earlier version of this experiment (random-versus-temporal comparison, cost-optimised thresholds) is kept in `03_advanced/old/` for reference.

See `docs/Thesis_Report.docx` for the full discussion.
