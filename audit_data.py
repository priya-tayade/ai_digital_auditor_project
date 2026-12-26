import pandas as pd

# Load datasets
hr = pd.read_csv("hr.csv")
finance = pd.read_csv("finance.csv")

# Create a common key using employee ID and pay period
hr["key"] = hr["employee_id"] + "_" + hr["pay_period"]
finance["key"] = finance["employee_id"] + "_" + finance["pay_period"]

# 1. Find employees missing from Finance
missing_payments = hr[~hr["key"].isin(finance["key"])]

# 2. Find Finance records missing from HR
unknown_employees = finance[~finance["key"].isin(hr["key"])]

# 3. Find salary mismatches
comparison = pd.merge(
    hr,
    finance,
    on="key",
    suffixes=("_hr", "_finance")
)

mismatches = comparison[
    comparison["expected_salary"] != comparison["paid_amount"]
]

# 4. Find duplicate Finance records
duplicates = finance[
    finance.duplicated(subset=["key"], keep=False)
]

# Display results
print("\n--- MISSING PAYMENTS ---")
print(missing_payments[["employee_id", "expected_salary"]])

print("\n--- UNKNOWN EMPLOYEES ---")
print(unknown_employees[["employee_id", "paid_amount"]])

print("\n--- SALARY MISMATCHES ---")
print(mismatches[
    ["employee_id_hr", "expected_salary", "paid_amount"]
])

print("\n--- DUPLICATE RECORDS ---")
print(duplicates[["employee_id", "paid_amount"]])

# Save audit findings into separate CSV reports

missing_payments.to_csv("missing_payments.csv", index=False)

unknown_employees.to_csv("unknown_employees.csv", index=False)

mismatches.to_csv("salary_mismatches.csv", index=False)

duplicates.to_csv("duplicate_records.csv", index=False)

print("\nAll audit reports generated successfully!")