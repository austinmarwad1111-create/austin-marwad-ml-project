"""Advanced level: credit card fraud detection under extreme class imbalance.

A time-ordered, alert-budgeted comparison of supervised, anomaly-based and
hybrid models, with engineered features, repeated seeds, bootstrap intervals
and a rolling-window robustness check.

Protocol (main experiment)
--------------------------
* Data are used as supplied (284,807 rows, rows are in non-decreasing Time).
* Chronological split of about 60% / 20% / 20% (train / validation / test).
  Boundaries are moved to the nearest change in Time, so rows recorded in
  the same second are never split across periods.
* Every preprocessing statistic and model is fitted on the training period
  only. The validation period is used only to choose an alert cutoff (its
  99.5th percentile score). The test period is used only for reporting.
* Two ways of reading the same scores on the test period:
    (a) fixed review capacity: take the K highest-scoring transactions,
        K = 0.5% of the test rows (about 285);
    (b) cutoff transfer: apply the validation cutoff unchanged to test.

Models
------
Baselines (30 raw predictors, standardised and clipped to [-15, 15]):
  1. class-weighted logistic regression (L2)
  2. Gaussian naive Bayes
  3. Mahalanobis distance from the legitimate training transactions
Extensions (engineered features: V1-V28, log amount, cyclic hour of day):
  4. class-weighted logistic regression on engineered features
  5. Isolation Forest (unsupervised, no labels)
  6. Random Forest
  7. Gradient boosting
  8. Hybrid: gradient boosting + anomaly features (Isolation Forest score,
     PCA reconstruction error, Mahalanobis distance), fitted on train only

Run:  python src/fraud_pipeline.py        (about 12 minutes on 2 CPU cores)
"""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                              RandomForestClassifier)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEEDS = [0, 1, 2]
TRAIN_FRAC, VAL_FRAC = 0.60, 0.20      # test = remaining 20%
ALERT_RATE = 0.005                     # review capacity: 0.5% of a period
CUTOFF_Q = 1 - ALERT_RATE              # validation cutoff = 99.5th percentile
REVIEW_COST = 5.0                      # assumed cost of reviewing one alert
CLIP = 15.0
BOOT_REPS = 200
ROLL_EDGES = [0.50, 0.625, 0.75, 0.875, 1.0]   # rolling-origin windows

BASELINES = ["Weighted logistic regression", "Gaussian naive Bayes",
             "Mahalanobis distance"]
EXTENSIONS = ["Logistic regression (engineered)", "Isolation Forest",
              "Random Forest", "Gradient boosting", "Hybrid (boosting + anomaly)"]
MODELS = BASELINES + EXTENSIONS
STOCHASTIC = {"Isolation Forest", "Random Forest", "Gradient boosting",
              "Hybrid (boosting + anomaly)"}


# --------------------------------------------------------------------------
# Data, split and features
# --------------------------------------------------------------------------
def load():
    df = pd.read_csv(ROOT / "data" / "creditcard.csv")
    assert (df["Time"].diff().dropna() >= 0).all(), "rows must be time-ordered"
    return df


def group_starts(time_col):
    """Index of the first row of every distinct Time value."""
    t = np.asarray(time_col)
    return np.r_[0, np.nonzero(np.diff(t))[0] + 1]


def boundary(starts, n, frac):
    """Row index of the Time-group start nearest to frac * n."""
    return int(starts[np.argmin(np.abs(starts - frac * n))])


BASE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def base_matrix(df):
    return df[BASE_COLS].to_numpy(float)


def eng_matrix(df):
    """V1-V28 + log amount + cyclic hour (no raw Time, no raw Amount)."""
    X = df[[f"V{i}" for i in range(1, 29)]].copy()
    X["log_amount"] = np.log1p(df["Amount"])
    hour = (df["Time"] // 3600) % 24
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return X


def standardise(X, n_train):
    """z-scores from the training rows only, clipped to [-CLIP, CLIP]."""
    mu, sd = X[:n_train].mean(0), X[:n_train].std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return np.clip((X - mu) / sd, -CLIP, CLIP)


# --------------------------------------------------------------------------
# Baseline models (written out explicitly, no black-box library calls)
# --------------------------------------------------------------------------
def fit_logistic(Z, y, lam=0.02):
    """Weighted logistic regression.

    Objective = mean_i w_i * logloss_i + (lam / 2) * ||beta||^2, with class
    weights w = N / (2 * N_class) so each class has equal total weight. The
    intercept is not penalised. Solved with L-BFGS.
    """
    N, p = Z.shape
    pos = y.sum()
    w = np.where(y == 1, N / (2 * pos), N / (2 * (N - pos)))

    def objective(theta):
        s = theta[0] + Z @ theta[1:]
        loss = (w * (np.logaddexp(0, s) - y * s)).sum() / N
        grad_s = w * (1 / (1 + np.exp(-s)) - y) / N
        grad = np.r_[grad_s.sum(), Z.T @ grad_s]
        beta = theta[1:]
        return (loss + 0.5 * lam * beta @ beta,
                grad + np.r_[0.0, lam * beta])

    res = minimize(objective, np.zeros(p + 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000, "maxfun": 5000})
    return res.x


def score_logistic(theta, Z):
    return theta[0] + Z @ theta[1:]


class GaussianNB:
    """Per-class, per-feature Gaussians; score = log-likelihood ratio."""

    def fit(self, Z, y, var_floor=1e-4):
        self.params = {}
        for c in (0, 1):
            m = Z[y == c]
            self.params[c] = (m.mean(0), np.maximum(m.var(0), var_floor),
                              (y == c).mean())
        return self

    def _ll(self, Z, c):
        mu, var, prior = self.params[c]
        return (-0.5 * (np.log(2 * np.pi * var) + (Z - mu) ** 2 / var)).sum(1) + np.log(prior)

    def score(self, Z):
        return self._ll(Z, 1) - self._ll(Z, 0)


class Mahalanobis:
    """Squared Mahalanobis distance from the legitimate training centre.

    The covariance is shrunk 10% towards its diagonal and a small ridge is
    added so that it can be inverted safely.
    """

    def fit(self, Z, y, shrink=0.10, ridge=1e-5):
        L = Z[y == 0]
        self.centre = L.mean(0)
        S = np.cov(L, rowvar=False)
        S = (1 - shrink) * S + shrink * np.diag(np.diag(S)) + ridge * np.eye(S.shape[0])
        self.inv = np.linalg.inv(S)
        return self

    def score(self, Z):
        d = Z - self.centre
        return np.einsum("ij,jk,ik->i", d, self.inv, d)


# --------------------------------------------------------------------------
# Fitting every model on rows[:n_train] and scoring rows[n_train:hi]
# --------------------------------------------------------------------------
def make_forest(seed):
    return RandomForestClassifier(
        n_estimators=200, max_depth=14, min_samples_leaf=3,
        class_weight="balanced_subsample", n_jobs=-1, random_state=seed)


def make_boosting(seed):
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        class_weight="balanced", random_state=seed)


def fit_and_score(df, n_train, hi, seed, models=MODELS, keep=False):
    """Return {model: scores for rows n_train..hi-1} (+ artefacts if keep)."""
    y = df["Class"].to_numpy()
    ytr = y[:n_train]
    sl = slice(n_train, hi)
    out, art = {}, {}

    Zb = standardise(base_matrix(df.iloc[:hi]), n_train)
    if "Weighted logistic regression" in models:
        out["Weighted logistic regression"] = score_logistic(
            fit_logistic(Zb[:n_train], ytr), Zb)[sl]
    if "Gaussian naive Bayes" in models:
        out["Gaussian naive Bayes"] = GaussianNB().fit(Zb[:n_train], ytr).score(Zb)[sl]
    if "Mahalanobis distance" in models:
        out["Mahalanobis distance"] = Mahalanobis().fit(Zb[:n_train], ytr).score(Zb)[sl]

    E = eng_matrix(df.iloc[:hi])
    Ze = standardise(E.to_numpy(float), n_train)
    if "Logistic regression (engineered)" in models:
        out["Logistic regression (engineered)"] = score_logistic(
            fit_logistic(Ze[:n_train], ytr), Ze)[sl]

    need_anom = {"Isolation Forest", "Hybrid (boosting + anomaly)"} & set(models)
    if need_anom:
        iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)
        iso.fit(Ze[:n_train])                       # no labels used
        pca = PCA(n_components=10, random_state=seed).fit(Ze[:n_train])
        iso_score = -iso.score_samples(Ze)          # higher = more anomalous
        recon = Ze - pca.inverse_transform(pca.transform(Ze))
        pca_err = np.sqrt((recon ** 2).sum(1))
        maha = Mahalanobis().fit(Ze[:n_train], ytr).score(Ze)
        if "Isolation Forest" in models:
            out["Isolation Forest"] = iso_score[sl]

    if "Random Forest" in models:
        rf = make_forest(seed).fit(E.iloc[:n_train], ytr)
        out["Random Forest"] = rf.predict_proba(E.iloc[n_train:])[:, 1]
    if "Gradient boosting" in models:
        gb = make_boosting(seed).fit(E.iloc[:n_train], ytr)
        out["Gradient boosting"] = gb.predict_proba(E.iloc[n_train:])[:, 1]
    if "Hybrid (boosting + anomaly)" in models:
        H = E.copy()
        H["iso_score"], H["pca_recon_err"], H["mahalanobis"] = iso_score, pca_err, maha
        hyb = make_boosting(seed).fit(H.iloc[:n_train], ytr)
        out["Hybrid (boosting + anomaly)"] = hyb.predict_proba(H.iloc[n_train:])[:, 1]
        if keep:
            art["hybrid"], art["H"] = hyb, H
    return (out, art) if keep else out


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def top_k_metrics(y, amount, s, K):
    """Metrics when exactly K transactions can be reviewed."""
    top = np.argsort(-s, kind="stable")[:K]
    tp = int(y[top].sum())
    total_fraud = int(y.sum())
    fraud_amt = amount[y == 1].sum()
    caught_amt = amount[top][y[top] == 1].sum()
    cost = (fraud_amt - caught_amt) + REVIEW_COST * K
    return {"tp_at_k": tp, "fp_at_k": K - tp, "precision_at_k": tp / K,
            "recall_at_k": tp / total_fraud,
            "amount_recall": caught_amt / fraud_amt,
            "cost_at_k": cost, "saving_pct": 100 * (fraud_amt - cost) / fraud_amt}


def cutoff_metrics(y, s, cutoff):
    flag = s >= cutoff
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
    fn = int(((~flag) & (y == 1)).sum()); tn = int(((~flag) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"alerts": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1}


def ranking_metrics(y, s):
    return {"ap": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s)}


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def main_experiment(df, a, b):
    y = df["Class"].to_numpy(); amount = df["Amount"].to_numpy()
    n = len(df)
    yv, yt = y[a:b], y[b:]
    at = amount[b:]
    K = int(round(ALERT_RATE * len(yt)))
    rows_rank, rows_cut, test_scores, art_seed0 = [], [], {}, None
    for seed in SEEDS:
        t0 = time.time()
        models = MODELS if seed == 0 else [m for m in MODELS if m in STOCHASTIC]
        keep = seed == 0
        res = fit_and_score(df, a, n, seed, models=models, keep=keep)
        if keep:
            res, art_seed0 = res
        for name, s_all in res.items():
            sv, st = s_all[: b - a], s_all[b - a:]
            cutoff = np.quantile(sv, CUTOFF_Q)
            rec = {"model": name, "seed": seed, **ranking_metrics(yt, st),
                   **top_k_metrics(yt, at, st, K)}
            rows_rank.append(rec)
            rows_cut.append({"model": name, "seed": seed, "cutoff": cutoff,
                             **cutoff_metrics(yt, st, cutoff)})
            if seed == 0:
                test_scores[name] = st
        print(f"  seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    # Deterministic models are the same for every seed: copy seed-0 rows.
    det = [r for r in rows_rank if r["model"] not in STOCHASTIC]
    det_c = [r for r in rows_cut if r["model"] not in STOCHASTIC]
    for seed in SEEDS[1:]:
        rows_rank += [{**r, "seed": seed} for r in det]
        rows_cut += [{**r, "seed": seed} for r in det_c]
    return (pd.DataFrame(rows_rank), pd.DataFrame(rows_cut), test_scores, K,
            art_seed0)


def bootstrap_ci(yt, test_scores, K, reps=BOOT_REPS, seed=123):
    """95% bootstrap intervals (resampling test transactions) for AP, TP@K."""
    rng = np.random.default_rng(seed)
    n = len(yt)
    idx = [rng.integers(0, n, n) for _ in range(reps)]
    rows = []
    for name, s in test_scores.items():
        ap, tp = [], []
        for ix in idx:
            yy, ss = yt[ix], s[ix]
            ap.append(average_precision_score(yy, ss))
            tp.append(yy[np.argsort(-ss, kind="stable")[:K]].sum())
        rows.append({"model": name,
                     "ap_lo": np.percentile(ap, 2.5), "ap_hi": np.percentile(ap, 97.5),
                     "tp_lo": np.percentile(tp, 2.5), "tp_hi": np.percentile(tp, 97.5)})
    return pd.DataFrame(rows)


def rolling_origin(df, starts):
    """Expanding-window check: train on the past, test on the next window."""
    n = len(df); y = df["Class"].to_numpy(); amount = df["Amount"].to_numpy()
    edges = [boundary(starts, n, f) if f < 1 else n for f in ROLL_EDGES]
    rows = []
    for k in range(len(edges) - 1):
        n_train, hi = edges[k], edges[k + 1]
        t0 = time.time()
        res = fit_and_score(df, n_train, hi, seed=0)
        yt, at = y[n_train:hi], amount[n_train:hi]
        K = int(round(ALERT_RATE * len(yt)))
        for name, s in res.items():
            rows.append({"window": k + 1, "train_rows": n_train, "test_rows": hi - n_train,
                         "test_frauds": int(yt.sum()), "K": K, "model": name,
                         **ranking_metrics(yt, s), **top_k_metrics(yt, at, s, K)})
        print(f"  window {k + 1}/{len(edges) - 1} done in {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def make_figures(yt, test_scores, summary, roll, art, df, b):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.8, 5))
    for name, s in test_scores.items():
        p, r, _ = precision_recall_curve(yt, s)
        ax.plot(r, p, label=f"{name} (AP={average_precision_score(yt, s):.3f})", lw=1.4)
    ax.axhline(yt.mean(), color="grey", ls=":", lw=1)
    ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02),
           title="Precision-recall curves on the test period (seed 0)")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "pr_curves.png", dpi=170); plt.close(fig)

    order = summary.sort_values("precision_at_k")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(order.index, 100 * order["precision_at_k"], color="#1d7f8c")
    for i, v in enumerate(100 * order["precision_at_k"]):
        ax.text(v + 0.6, i, f"{v:.1f}%", va="center", fontsize=8)
    ax.set(xlabel="Fraud share among the highest-risk test transactions (%)",
           title="Precision at the fixed review capacity")
    fig.tight_layout(); fig.savefig(OUT / "precision_at_capacity.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for name, g in roll.groupby("model"):
        ax.plot(g["window"], g["ap"], marker="o", lw=1.3, label=name)
    ax.set(xlabel="Rolling window (later = more recent)", ylabel="Average precision",
           xticks=sorted(roll["window"].unique()),
           title="Average precision in four successive test windows")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "rolling_ap.png", dpi=170); plt.close(fig)

    H = art["H"].iloc[b:]; yy = df["Class"].to_numpy()[b:]
    imp = permutation_importance(art["hybrid"], H, yy, scoring="average_precision",
                                 n_repeats=3, random_state=0, n_jobs=1)
    s = pd.Series(imp.importances_mean, index=H.columns).sort_values()
    s.to_csv(OUT / "permutation_importance.csv", header=["ap_drop"])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(s.tail(12).index, s.tail(12).values, color="#1d7f8c")
    ax.set(xlabel="Drop in average precision when the feature is shuffled",
           title="Hybrid model: twelve most important features")
    fig.tight_layout(); fig.savefig(OUT / "feature_importance.png", dpi=170); plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    t_start = time.time()
    df = load()
    n = len(df)
    starts = group_starts(df["Time"])
    a, b = boundary(starts, n, TRAIN_FRAC), boundary(starts, n, TRAIN_FRAC + VAL_FRAC)
    y = df["Class"].to_numpy()
    split = pd.DataFrame({
        "period": ["Training", "Validation", "Test"],
        "rows": [a, b - a, n - b],
        "frauds": [int(y[:a].sum()), int(y[a:b].sum()), int(y[b:].sum())],
        "time_from": [df["Time"].iloc[0], df["Time"].iloc[a], df["Time"].iloc[b]],
        "time_to": [df["Time"].iloc[a - 1], df["Time"].iloc[b - 1], df["Time"].iloc[-1]]})
    split["prevalence_pct"] = 100 * split["frauds"] / split["rows"]
    split.to_csv(OUT / "split_summary.csv", index=False)
    print(split.to_string(index=False), flush=True)

    print("main experiment", flush=True)
    ranks, cuts, test_scores, K, art = main_experiment(df, a, b)
    ranks.to_csv(OUT / "all_runs_ranking.csv", index=False)
    cuts.to_csv(OUT / "all_runs_cutoff.csv", index=False)

    agg = (ranks.groupby("model")
           .agg(ap=("ap", "mean"), ap_sd=("ap", "std"), roc_auc=("roc_auc", "mean"),
                tp_at_k=("tp_at_k", "mean"), tp_sd=("tp_at_k", "std"),
                precision_at_k=("precision_at_k", "mean"),
                recall_at_k=("recall_at_k", "mean"),
                amount_recall=("amount_recall", "mean"),
                saving_pct=("saving_pct", "mean"))
           .reindex(MODELS))
    agg.to_csv(OUT / "main_results.csv")
    cut_agg = (cuts.groupby("model")[["alerts", "tp", "fp", "fn", "tn",
                                      "precision", "recall", "f1"]].mean().reindex(MODELS))
    cut_agg.to_csv(OUT / "cutoff_transfer.csv")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(agg.round(4)); print(cut_agg.round(3), flush=True)

    yt = y[b:]
    print("bootstrap", flush=True)
    ci = bootstrap_ci(yt, test_scores, K)
    ci.to_csv(OUT / "bootstrap_ci.csv", index=False)

    print("rolling-origin windows", flush=True)
    roll = rolling_origin(df, starts)
    roll.to_csv(OUT / "rolling_origin.csv", index=False)
    print(roll.pivot(index="model", columns="window", values="ap").reindex(MODELS).round(3))

    make_figures(yt, test_scores, agg, roll, art, df, b)

    dup = int(df.duplicated().sum())
    (OUT / "headline.json").write_text(json.dumps({
        "rows": n, "frauds": int(y.sum()), "duplicates_kept": dup,
        "capacity_K": K, "test_rows": int(len(yt)), "test_frauds": int(yt.sum()),
        "review_cost": REVIEW_COST, "seeds": SEEDS,
        "runtime_seconds": round(time.time() - t_start)}, indent=2))
    print(f"total {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
