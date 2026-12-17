# Viva Preparation Notes

Read the code once yourself before the viva. You will be asked to explain it line by line, so make sure every answer below is something you can say in your own words. Where a number is quoted, it comes from `03_advanced/results/`.

## 1. Basic: number guessing game

**Q: Why is the default number of tries ceil(log2(100)) = 7?** Each guess with feedback ("low"/"high") lets you discard half the remaining range. A range of 100 values needs at most ceil(log2(100)) = 7 halvings. This is binary search.

**Q: What does `check_guess` return and why is it separate from `play`?** It returns "low", "high" or "correct". Keeping it a pure function (no input/print) makes it testable.

**Q: What do the tests prove?** `test_binary_search_always_wins_in_budget` plays binary search against every secret from 1 to 100 and checks it always wins within 7 tries.

## 2. Intermediate: spam detection

**Q: Why remove duplicates before splitting?** 403 of the 5,574 messages were exact duplicates. If a copy is in train and another in test, the model is graded on something it memorised.

**Q: What is TF-IDF?** Term frequency times inverse document frequency: a word scores high if it is frequent in a message but rare across messages. `sublinear_tf=True` uses 1 + log(tf) to damp repeated words; `ngram_range=(1,2)` adds word pairs.

**Q: Why stratified split and F1/precision/recall, not accuracy?** Spam is about 13% of messages; predicting "ham" always would be about 87% accurate.

**Q: How was the best model chosen?** By 5-fold CV F1 on the training split, not on the test set. Logistic Regression had the best CV F1 (0.930), but Naive Bayes had the highest test F1 (0.932). The differences are small and within noise.

**Q: Why does Naive Bayes work on text?** It assumes words are conditionally independent given the class, which is false but gives a fast, often strong linear classifier on word counts or TF-IDF.

## 3. Advanced: fraud detection

### Problem and protocol
**Q: Why not accuracy?** Only 0.1727% are fraud; always predicting "legitimate" is 99.83% accurate and finds nothing.

**Q: PR-AUC (average precision) vs ROC-AUC?** ROC uses the false positive rate, which is tiny because there are so many negatives, so ROC-AUC is high for weak detectors too (all three baselines are 0.956 to 0.985, yet AP is 0.69, 0.06 and 0.13). AP uses precision, which directly shows how many alerts are fraud. The random reference for AP is the prevalence, 0.13%.

**Q: Why a chronological split?** In deployment the model scores future transactions. Train on the past, validate on the next block, test on the latest.

**Q: Why are Time groups kept together?** Rows recorded in the same second must not straddle a boundary, so each boundary is moved to the nearest change in Time. That gives 170,882 / 56,964 / 56,961 rows (60/20/20).

**Q: What is leakage and how did you avoid it?** Anything from validation/test influencing training. Mean and standard deviation are computed on training rows only; models are fitted on training only; the cutoff comes from validation only; test labels are only used for the final numbers.

**Q: What is "fixed review capacity" and K = 285?** Investigators can review a limited number of alerts. K = 285 is 0.5% of the test rows. Take each model's 285 highest scores, and count how many are fraud (TP@K).

**Q: What is "cutoff transfer"?** Take the 99.5th percentile of the validation scores as a numeric cutoff and apply it unchanged to test. It answers how many alerts result when a cutoff is carried forward. It does not give 285 alerts: logistic regression gave 231, naive Bayes 160, Mahalanobis 176, gradient boosting 306.

### Models (be ready to explain line by line)
**Q: Explain your logistic regression.** Weighted mean log-loss + (lambda/2) * ||beta||^2 with lambda = 0.02, intercept not penalised, solved with L-BFGS. Weights N/(2 N_c) give both classes equal total weight. The score is the linear score, not a calibrated probability.

**Q: Why class weights and not SMOTE?** Weights keep the natural prevalence and don't create synthetic points in anonymised features whose meaning is unknown. Resampling is a reasonable alternative I did not test.

**Q: Gaussian naive Bayes?** One Gaussian per feature per class; score = log-likelihood ratio of fraud vs legitimate; variance floored at 0.0001. Assumes independent features, which is unlikely to hold.

**Q: Mahalanobis distance?** Distance from the centre of legitimate training transactions, using the covariance (shrunk 10% to its diagonal plus a small ridge so it can be inverted). It measures "how unusual compared with normal".

**Q: Why clip at [-15, 15]?** To limit the influence of extreme standardised values on the linear and Gaussian calculations.

**Q: What features did you engineer and why?** log(1 + Amount) because Amount is skewed; sine and cosine of hour of day so 23:00 and 00:00 are close. Raw Time and raw Amount are dropped in the engineered set because absolute Time has no meaning outside the two days and would make later rows look "unusual".

**Q: Isolation Forest and the hybrid?** Isolation Forest scores how quickly random splits isolate a point (labels not used). The hybrid appends the Isolation Forest score, a PCA reconstruction error and the Mahalanobis distance to the boosting features, all fitted on train only.

### Results
**Q: Which model is best?** Depends on the question. Best baseline: weighted logistic regression (AP 0.6943, 64 of 75 frauds in the top 285, precision 22.46%, recall 85.33%). Best ranking: Random Forest (AP 0.8144). But at the 285-alert capacity Random Forest finds 63.3 frauds on average, no more than logistic regression's 64.

**Q: Did engineered features or the hybrid help?** No measurable gain. Logistic regression with engineered features: AP 0.6897 vs 0.6943, same 64 frauds. Hybrid AP 0.7636 vs plain boosting 0.7675, seed SD about 0.019. A possible explanation is that V1-V28 are already PCA-derived, but I did not test this.

**Q: How reliable are these results?** Not very, because there are only 75 test frauds. Bootstrap 95% intervals for AP: logistic regression 0.593 to 0.805, Random Forest 0.723 to 0.887, so they overlap. One fraud changes recall by 1.33 percentage points. The difference between the strong models and naive Bayes, Mahalanobis or Isolation Forest is clear.

**Q: What did the rolling windows show?** Four expanding windows (K = 178). Logistic regression best in window 1 (0.847), but 0.583 in window 4. Gradient boosting best in window 2 (0.764), Random Forest best in windows 3 and 4 (0.874, 0.740). A tendency for tree ensembles to hold up better, not proof; windows have 35 to 94 frauds and overlap the main experiment.

**Q: Which frauds are missed?** Ten frauds missed by both logistic regression and Random Forest, amounts 0.00, 1.00, 2.47, 7.59, 19.95, 42.53, 187.11, 357.95, 634.30, 1,096.99, which is 30.4% of the test fraud amount (7,729.26). Median amount of frauds found: 3.14; missed: 31.24. So recall (85.3%) is higher than amount recall (69.4%).

**Q: What is the cost / saving?** Cost at capacity = fraud amount not captured + 5 x 285. The review cost of 5 is an assumption. Logistic regression saves 50.9% relative to no review; naive Bayes loses money (-13.8%).

**Q: What is the biggest weakness?** Short data (two days), anonymised features, few frauds per period, no tuning, and the copy of the data I used is a mirror with values rounded to nine decimals.

**Q: What would you do next?** Longer data and more windows, tuning and other tree libraries, richer features (velocity, merchant history), amount-aware training, and monitoring the score distribution.

## Numbers to remember
* 284,807 rows, 492 frauds (0.1727%), 1,081 duplicates kept; two days (172,792 s).
* Splits: 170,882 / 56,964 / 56,961 rows; 360 / 57 / 75 frauds; prevalence 0.2107% / 0.1001% / 0.1317%.
* K = 285. Baselines AP: 0.6943 / 0.0619 / 0.1311; frauds in top 285: 64 / 27 / 39.
* Extensions AP: engineered logistic 0.6897, Isolation Forest 0.0413, Random Forest 0.8144, boosting 0.7675, hybrid 0.7636.
* Logistic cutoff transfer: 231 alerts, 63 TP, 168 FP, 12 FN, precision 27.3%, recall 84.0%.
* Missed by both: 10 frauds, 30.4% of fraud amount.
