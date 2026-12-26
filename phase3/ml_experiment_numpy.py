"""Compare three ways of finding unusual payments, using the answer key.
Uses our own NumPy Isolation Forest (isolation_forest.py), so no scikit-learn needed.

Run:  python ml_experiment_numpy.py
"""
import pandas as pd
from isolation_forest import IsolationForest

KEYS = ["employee_id", "pay_period"]
AMOUNT_ERRORS = {"overpay", "underpay", "salary_jump", "extreme_amount"}

hr = pd.read_csv("hr_large.csv")
fin = pd.read_csv("finance_large.csv")
truth = pd.read_csv("ground_truth.csv")

fin = fin.drop_duplicates(subset=KEYS, keep="first")
df = hr.merge(fin, on=KEYS, how="inner")

# ---- features the model learns from ----
df["pay_ratio"] = df["paid_amount"] / df["expected_salary"]
df["vs_own_history"] = df["paid_amount"] / df.groupby("employee_id")["paid_amount"].transform("median")
FEATURES = ["paid_amount", "pay_ratio", "vs_own_history"]

df = df.merge(truth, on=KEYS, how="left")
df["is_error"] = df["anomaly_type"].isin(AMOUNT_ERRORS)

# ---- method 1: rule ----
df["rule"] = df["paid_amount"] != df["expected_salary"]

# ---- method 2: IQR on paid_amount ----
q1, q3 = df["paid_amount"].quantile([0.25, 0.75])
iqr = q3 - q1
df["iqr"] = (df["paid_amount"] < q1 - 1.5 * iqr) | (df["paid_amount"] > q3 + 1.5 * iqr)

# ---- method 3: Isolation Forest (our own) ----
model = IsolationForest(n_trees=200, sample_size=256, contamination=0.04, random_state=42)
model.fit(df[FEATURES].values)
df["anomaly_score"] = model.score_samples(df[FEATURES].values)
df["iforest"] = model.predict(df[FEATURES].values)


def summarise(col):
    flagged = int(df[col].sum())
    tp = int((df[col] & df["is_error"]).sum())
    precision = tp / flagged if flagged else 0.0
    recall = tp / int(df["is_error"].sum())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return flagged, tp, precision, recall, f1


print(f"\nRows judged: {len(df)} | real amount errors hidden in them: {int(df['is_error'].sum())}\n")
print(f"{'Method':<28}{'Flagged':>8}{'Correct':>9}{'Precision':>11}{'Recall':>8}{'F1':>7}")
for name, col in [("Rule: paid != expected", "rule"),
                  ("IQR on paid_amount", "iqr"),
                  ("Isolation Forest (ours)", "iforest")]:
    f, tp, p, r, f1 = summarise(col)
    print(f"{name:<28}{f:>8}{tp:>9}{p:>11.2f}{r:>8.2f}{f1:>7.2f}")

print("\nHow many errors of each type did each method catch?")
rows = []
for kind in sorted(AMOUNT_ERRORS):
    sub = df[df["anomaly_type"] == kind]
    rows.append((kind, len(sub), int(sub["rule"].sum()), int(sub["iqr"].sum()), int(sub["iforest"].sum())))
print(pd.DataFrame(rows, columns=["error type", "total", "rule", "IQR", "iforest"]).to_string(index=False))

print("\nTop 10 most unusual payments according to Isolation Forest:")
top = df.sort_values("anomaly_score", ascending=False).head(10)
print(top[KEYS + ["expected_salary", "paid_amount", "anomaly_score", "anomaly_type"]]
      .fillna({"anomaly_type": "-"}).round(3).to_string(index=False))
