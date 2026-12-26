import pandas as pd

# -------------------------
# 1. Generate HR Dataset
# -------------------------

hr_data = {
    "employee_id": [
        "E101", "E102", "E103", "E104",
        "E105", "E106", "E107", "E108"
    ],
    "pay_period": ["Dec-2026"] * 8,
    "expected_salary": [
        30000, 35000, 40000, 32000,
        45000, 38000, 42000, 36000
    ]
}

hr_df = pd.DataFrame(hr_data)

# Save HR dataset
hr_df.to_csv("hr.csv", index=False)


# -------------------------
# 2. Generate Finance Dataset
# -------------------------

finance_data = {
    "employee_id": [
        "E101", "E102", "E103", "E105",
        "E106", "E107", "E108", "E108"
    ],
    "pay_period": ["Dec-2026"] * 8,
    "paid_amount": [
        30000, 45000, 40000, 45000,
        38000, 42000, 36000, 36000
    ]
}

finance_df = pd.DataFrame(finance_data)

# Save Finance dataset
finance_df.to_csv("finance.csv", index=False)


# -------------------------
# 3. Completion Message
# -------------------------

print("Datasets generated successfully!")

print("\nHR Dataset:")
print(hr_df)

print("\nFinance Dataset:")
print(finance_df)