"""Advanced level: credit card fraud detection.

Research question
-----------------
Do (a) a realistic time-ordered evaluation and (b) unsupervised anomaly
scores used as extra features improve fraud detection over the usual
random-split supervised baselines, when models are judged by PR-AUC and by
the money actually saved?

What is different from a typical Kaggle notebook
------------------------------------------------
1. Temporal split. Train on the earliest transactions, tune the decision
   threshold on a later validation block, test on the latest block. A random
   split lets the model see "future" fraud patterns, which is optimistic.
2. Hybrid model. IsolationForest and PCA reconstruction error are fitted
   WITHOUT labels on the training block only, then appended as features to a
   gradient-boosting classifier.
3. Cost-based threshold. Missing a fraud costs its Amount; a false alarm costs
   a fixed review fee. The threshold minimises validation cost, not F1.

Run:  python src/fraud_pipeline.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                              RandomForestClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEEDS = [0, 1, 2]
REVIEW_COST = 5.0          # cost of investigating one flagged transaction
TRAIN_FRAC, VAL_FRAC = 0.60, 0.15   # remaining 25% (latest in time) = test


# --------------------------------------------------------------------------
# Data and features
# --------------------------------------------------------------------------
def load():
    df = pd.read_csv(ROOT / "data" / "creditcard.csv")
    n0 = len(df)
    df = df.drop_duplicates().sort_values("Time").reset_index(drop=True)
    print(f"rows {n0} -> {len(df)} after dropping exact duplicates; "
          f"fraud rate {df.Class.mean():.4%}")
    return df


def engineer(df):
    """Add features. V1..V28 are already PCA components (anonymised)."""
    X = df.drop(columns=["Class", "Time"]).copy()
    X["log_amount"] = np.log1p(df["Amount"])
    hour = (df["Time"] // 3600) % 24
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    X = X.drop(columns=["Amount"])
    return X, df["Class"].to_numpy(), df["Amount"].to_numpy()


def temporal_split(n):
    a, b = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
    return slice(0, a), slice(a, b), slice(b, n)


class AnomalyFeatures:
    """Unsupervised scores fitted on training rows only (no labels used)."""

    def __init__(self, seed):
        self.scaler = StandardScaler()
        self.iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)
        self.pca = PCA(n_components=10, random_state=seed)

    def fit(self, X):
        Z = self.scaler.fit_transform(X)
        self.iso.fit(Z)
        self.pca.fit(Z)
        return self

    def transform(self, X):
        Z = self.scaler.transform(X)
        iso_score = -self.iso.score_samples(Z)          # higher = more anomalous
        recon = Z - self.pca.inverse_transform(self.pca.transform(Z))
        out = X.copy()
        out["iso_score"] = iso_score
        out["pca_recon_err"] = np.sqrt((recon ** 2).sum(axis=1))
        return out


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def total_cost(y, amount, flagged):
    missed = amount[(y == 1) & (~flagged)].sum()
    false_alarms = ((y == 0) & flagged).sum() * REVIEW_COST
    caught_review = ((y == 1) & flagged).sum() * REVIEW_COST
    return missed + false_alarms + caught_review


def best_threshold(y, amount, score):
    """Threshold on validation scores that minimises monetary cost."""
    cands = np.unique(np.quantile(score, np.linspace(0.90, 0.9999, 300)))
    costs = [total_cost(y, amount, score >= t) for t in cands]
    return cands[int(np.argmin(costs))]


def evaluate(name, y_val, a_val, s_val, y_te, a_te, s_te):
    t = best_threshold(y_val, a_val, s_val)
    flagged = s_te >= t
    cost = total_cost(y_te, a_te, flagged)
    baseline = a_te[y_te == 1].sum()                     # flag nothing
    tp = int(((y_te == 1) & flagged).sum())
    fp = int(((y_te == 0) & flagged).sum())
    return {
        "model": name,
        "pr_auc": average_precision_score(y_te, s_te),
        "roc_auc": roc_auc_score(y_te, s_te),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(int(y_te.sum()), 1),
        "flagged": int(flagged.sum()),
        "cost": float(cost),
        "baseline_cost": float(baseline),
        "saving_pct": float(100 * (baseline - cost) / baseline),
    }


# --------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------
def make_models(seed):
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=14, min_samples_leaf=3,
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
            class_weight="balanced", random_state=seed),
    }


def run_seed(seed, X, y, amount, tr, va, te):
    rows, scores = [], {}
    Xtr, Xva, Xte = X.iloc[tr], X.iloc[va], X.iloc[te]
    ytr, yva, yte = y[tr], y[va], y[te]
    ava, ate = amount[va], amount[te]

    # Supervised baselines on engineered features.
    for name, model in make_models(seed).items():
        model.fit(Xtr, ytr)
        sv, st = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
        rows.append(evaluate(name, yva, ava, sv, yte, ate, st))
        scores[name] = st

    # Unsupervised only: IsolationForest score, no labels at all.
    af = AnomalyFeatures(seed).fit(Xtr)
    Ftr, Fva, Fte = af.transform(Xtr), af.transform(Xva), af.transform(Xte)
    rows.append(evaluate("IsolationForest (unsupervised)", yva, ava,
                         Fva["iso_score"].to_numpy(), yte, ate,
                         Fte["iso_score"].to_numpy()))
    scores["IsolationForest (unsupervised)"] = Fte["iso_score"].to_numpy()

    # Proposed hybrid: boosting on features + unsupervised anomaly scores.
    hyb = make_models(seed)["Gradient Boosting"]
    hyb.fit(Ftr, ytr)
    sv, st = hyb.predict_proba(Fva)[:, 1], hyb.predict_proba(Fte)[:, 1]
    rows.append(evaluate("Hybrid (Boosting + anomaly features)", yva, ava, sv,
                         yte, ate, st))
    scores["Hybrid (Boosting + anomaly features)"] = st

    for r in rows:
        r["seed"] = seed
    return rows, scores, hyb, Fte, yte


def random_split_check(X, y, seed=0):
    """Same boosting model, random split: shows how optimistic it is."""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y,
                                          random_state=seed)
    m = make_models(seed)["Gradient Boosting"].fit(Xtr, ytr)
    return average_precision_score(yte, m.predict_proba(Xte)[:, 1])


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    X, y, amount = engineer(df)
    tr, va, te = temporal_split(len(df))
    for nm, s in (("train", tr), ("val", va), ("test", te)):
        print(f"{nm}: {len(y[s])} rows, {int(y[s].sum())} frauds")

    all_rows, last = [], None
    for seed in SEEDS:
        rows, scores, hyb, Fte, yte = run_seed(seed, X, y, amount, tr, va, te)
        all_rows += rows
        last = (scores, hyb, Fte, yte)
        print("seed", seed, "done")

    res = pd.DataFrame(all_rows)
    summary = (res.groupby("model")
               .agg(pr_auc=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std"),
                    roc_auc=("roc_auc", "mean"), precision=("precision", "mean"),
                    recall=("recall", "mean"), cost=("cost", "mean"),
                    saving_pct=("saving_pct", "mean"))
               .sort_values("pr_auc", ascending=False))
    pd.set_option("display.width", 200)
    print(summary.round(4))
    summary.round(4).to_csv(OUT / "model_comparison.csv")
    res.to_csv(OUT / "all_runs.csv", index=False)

    # Random-split optimism check (one model, 3 seeds).
    rand_ap = float(np.mean([random_split_check(X, y, s) for s in SEEDS]))
    temporal_ap = float(res[res.model == "Gradient Boosting"].pr_auc.mean())
    print(f"Boosting PR-AUC: random split {rand_ap:.4f} vs temporal {temporal_ap:.4f}")

    scores, hyb, Fte, yte = last
    # Precision-recall curves (seed 2).
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(yte, s)
        ax.plot(r, p, label=f"{name} (AP={average_precision_score(yte, s):.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall on the latest 25% of time",
           ylim=(0, 1.02))
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "pr_curves.png", dpi=150)

    # Permutation importance for the hybrid model (PR-AUC drop), on test.
    imp = permutation_importance(hyb, Fte, yte, scoring="average_precision",
                                 n_repeats=5, random_state=0, n_jobs=-1)
    imp_s = pd.Series(imp.importances_mean, index=Fte.columns).sort_values()
    imp_s.to_csv(OUT / "permutation_importance.csv", header=["pr_auc_drop"])
    top = imp_s.tail(12)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(top.index, top.values)
    ax.set(xlabel="Drop in PR-AUC when shuffled", title="Hybrid model: top features")
    fig.tight_layout()
    fig.savefig(OUT / "feature_importance.png", dpi=150)

    (OUT / "headline.json").write_text(json.dumps({
        "random_split_boosting_pr_auc": rand_ap,
        "temporal_split_boosting_pr_auc": temporal_ap,
        "review_cost": REVIEW_COST,
        "split_sizes": {n: int(len(y[s])) for n, s in (("train", tr), ("val", va), ("test", te))},
        "test_frauds": int(yte.sum()),
    }, indent=2))


if __name__ == "__main__":
    main()
