"""Which test-period frauds are missed at the fixed review capacity?

Fits the weighted logistic regression and the Random Forest (seed 0) with the
same protocol as fraud_pipeline.py, takes the top-K transactions of each, and
describes the frauds that fall outside them.

Run:  python src/error_analysis.py   (about 1 minute)
"""

import numpy as np
import pandas as pd

import fraud_pipeline as fp

df = fp.load()
n = len(df)
starts = fp.group_starts(df["Time"])
a, b = fp.boundary(starts, n, fp.TRAIN_FRAC), fp.boundary(starts, n, fp.TRAIN_FRAC + fp.VAL_FRAC)
res = fp.fit_and_score(df, a, n, seed=0,
                       models=["Weighted logistic regression", "Random Forest"])

test = df.iloc[b:].reset_index(drop=True)
y = test["Class"].to_numpy()
K = int(round(fp.ALERT_RATE * len(test)))
caught = {}
for name, s in res.items():
    st = s[b - a:]
    top = np.argsort(-st, kind="stable")[:K]
    mask = np.zeros(len(test), bool); mask[top] = True
    caught[name] = mask

fraud = test[y == 1].copy()
fraud["caught_LR"] = caught["Weighted logistic regression"][y == 1]
fraud["caught_RF"] = caught["Random Forest"][y == 1]
fraud["caught_either"] = fraud["caught_LR"] | fraud["caught_RF"]
fraud["caught_both"] = fraud["caught_LR"] & fraud["caught_RF"]

summary = {
    "test_frauds": len(fraud),
    "caught_by_LR": int(fraud["caught_LR"].sum()),
    "caught_by_RF": int(fraud["caught_RF"].sum()),
    "caught_by_both": int(fraud["caught_both"].sum()),
    "caught_by_either": int(fraud["caught_either"].sum()),
    "missed_by_both": int((~fraud["caught_either"]).sum()),
}
print(summary)
missed = fraud[~fraud["caught_either"]]
print("missed by both: amounts")
print(missed["Amount"].round(2).tolist())
print("share of fraud amount: missed-by-both =",
      round(missed["Amount"].sum() / fraud["Amount"].sum(), 3))
print("fraud amount: median caught-either", fraud[fraud.caught_either]["Amount"].median(),
      "| median missed", missed["Amount"].median())
print("test fraud amounts, top 5:", fraud["Amount"].nlargest(5).round(2).tolist())
fraud[["Time", "Amount", "caught_LR", "caught_RF"]].to_csv(
    fp.OUT / "test_frauds_caught.csv", index=False)
pd.Series(summary).to_csv(fp.OUT / "error_analysis_summary.csv", header=["value"])
