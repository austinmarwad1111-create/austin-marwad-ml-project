"""Intermediate level: SMS spam detection.

Compares Naive Bayes, Logistic Regression and a linear SVM on TF-IDF
features. Uses a stratified split and cross-validation, and reports
precision/recall/F1 because spam is the minority class (~13%).

Run:  python spam_detection.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

HERE = Path(__file__).parent
SEED = 42

df = pd.read_csv(HERE / "data" / "sms.tsv", sep="\t", header=None,
                 names=["label", "text"])
df["y"] = (df["label"] == "spam").astype(int)
print(df["label"].value_counts().to_dict(), "duplicates:", df["text"].duplicated().sum())
# Identical messages in both train and test would leak answers and inflate the
# scores, so keep one copy of each distinct text before splitting.
df = df.drop_duplicates(subset="text").reset_index(drop=True)
print("after de-duplication:", df["label"].value_counts().to_dict())

# Stratified split keeps the spam ratio identical in train and test.
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["y"], test_size=0.2, stratify=df["y"], random_state=SEED)

# TF-IDF: lowercase, unigrams+bigrams, drop English stop words.
def tfidf():
    return TfidfVectorizer(lowercase=True, stop_words="english",
                           ngram_range=(1, 2), min_df=2, sublinear_tf=True)

models = {
    "Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(max_iter=1000, C=10,
                                              class_weight="balanced"),
    "Linear SVM": LinearSVC(C=1.0, class_weight="balanced"),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
results, fitted = {}, {}
for name, clf in models.items():
    pipe = make_pipeline(tfidf(), clf)
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="binary")
    results[name] = {"cv_f1": round(cv_f1, 4),
                     "accuracy": round(accuracy_score(y_test, pred), 4),
                     "precision": round(p, 4), "recall": round(r, 4),
                     "f1": round(f, 4)}
    fitted[name] = pipe
    print(name, results[name])

best = max(results, key=lambda k: results[k]["cv_f1"])  # chosen on CV, not test
print("Best on cross-validation:", best)

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_predictions(y_test, fitted[best].predict(X_test),
                                        display_labels=["ham", "spam"], ax=ax)
ax.set_title(f"{best}: test confusion matrix")
fig.tight_layout()
fig.savefig(HERE / "confusion_matrix.png", dpi=150)

(HERE / "results.json").write_text(json.dumps(
    {"best_by_cv": best, "models": results}, indent=2))
