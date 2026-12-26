"""Generate a larger HR + Finance dataset with deliberately injected errors.

Creates three files in the current folder:
  hr_large.csv, finance_large.csv, ground_truth.csv (the answer key)
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)          # fixed seed: same data every run

N_EMP = 200
PERIODS = ["Jul-2026", "Aug-2026", "Sep-2026", "Oct-2026", "Nov-2026", "Dec-2026"]

emp_ids = [f"E{i:03d}" for i in range(1, N_EMP + 1)]
base_salary = rng.integers(40, 181, size=N_EMP) * 500        # 20,000 to 90,000

rows = []
for eid, base in zip(emp_ids, base_salary):
    for period in PERIODS:
        variation = np.clip(rng.normal(0, 0.01), -0.03, 0.03)  # small natural variation
        rows.append((eid, period, int(round(base * (1 + variation)))))

hr = pd.DataFrame(rows, columns=["employee_id", "pay_period", "expected_salary"])
finance = hr.rename(columns={"expected_salary": "paid_amount"}).copy()

# ---- choose which rows get which error (no row is used twice) ----
order = rng.permutation(len(hr))
plan = [("overpay", 12), ("underpay", 8), ("salary_jump", 10), ("extreme_amount", 6),
        ("missing_payment", 6), ("duplicate", 5)]

truth, pos = [], 0
drop_idx, dup_idx = [], []
for kind, n in plan:
    for idx in order[pos:pos + n]:
        key = (hr.at[idx, "employee_id"], hr.at[idx, "pay_period"])
        truth.append((*key, kind))
        if kind == "overpay":
            finance.at[idx, "paid_amount"] = int(round(finance.at[idx, "paid_amount"] * (1 + rng.uniform(0.15, 0.5))))
        elif kind == "underpay":
            finance.at[idx, "paid_amount"] = int(round(finance.at[idx, "paid_amount"] * (1 - rng.uniform(0.15, 0.4))))
        elif kind == "salary_jump":      # HR and Finance BOTH wrong, so they still match
            f = 1 + rng.uniform(0.4, 0.8)
            hr.at[idx, "expected_salary"] = int(round(hr.at[idx, "expected_salary"] * f))
            finance.at[idx, "paid_amount"] = hr.at[idx, "expected_salary"]
        elif kind == "extreme_amount":   # an extra zero typed in both files
            hr.at[idx, "expected_salary"] *= 10
            finance.at[idx, "paid_amount"] = hr.at[idx, "expected_salary"]
        elif kind == "missing_payment":
            drop_idx.append(idx)
        elif kind == "duplicate":
            dup_idx.append(idx)
    pos += n

duplicates = finance.loc[dup_idx]
finance = finance.drop(index=drop_idx)
finance = pd.concat([finance, duplicates], ignore_index=True)

# payments to people who are not in HR
unknown = pd.DataFrame({
    "employee_id": ["E901", "E902", "E903"],
    "pay_period": ["Dec-2026"] * 3,
    "paid_amount": [31000, 45500, 28000],
})
finance = pd.concat([finance, unknown], ignore_index=True)
truth += [(r.employee_id, r.pay_period, "unknown_record") for r in unknown.itertuples()]

hr.to_csv("hr_large.csv", index=False)
finance.to_csv("finance_large.csv", index=False)
pd.DataFrame(truth, columns=["employee_id", "pay_period", "anomaly_type"]).to_csv("ground_truth.csv", index=False)

print(f"HR rows: {len(hr)} | Finance rows: {len(finance)} | injected errors: {len(truth)}")
print(pd.DataFrame(truth, columns=["e", "p", "type"])["type"].value_counts().to_string())
