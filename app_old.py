
import streamlit as st
import pandas as pd

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="AI Digital Auditor",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI Digital Auditor")
st.write("Automated HR and Finance Data Auditing System")

st.divider()

# =====================================
# DATASET UPLOAD
# =====================================

st.header("📂 Upload Datasets")

col1, col2 = st.columns(2)

with col1:
    hr_file = st.file_uploader(
        "Upload HR Dataset",
        type=["csv"],
        key="hr"
    )

with col2:
    finance_file = st.file_uploader(
        "Upload Finance Dataset",
        type=["csv"],
        key="finance"
    )

# =====================================
# AUDIT PROCESS
# =====================================

if hr_file is not None and finance_file is not None:

    hr = pd.read_csv(hr_file)
    finance = pd.read_csv(finance_file)

    required_hr = {
        "employee_id",
        "pay_period",
        "expected_salary"
    }

    required_finance = {
        "employee_id",
        "pay_period",
        "paid_amount"
    }

    if not required_hr.issubset(hr.columns):
        st.error("HR file is missing required columns.")

    elif not required_finance.issubset(finance.columns):
        st.error("Finance file is missing required columns.")

    else:

        st.success("Both datasets uploaded successfully!")

        with st.expander("Preview HR Dataset"):
            st.dataframe(hr, width="stretch")

        with st.expander("Preview Finance Dataset"):
            st.dataframe(finance, width="stretch")

        if st.button("🔍 Run Audit", type="primary"):

            # Convert salary columns into numeric values

            hr["expected_salary"] = pd.to_numeric(
                hr["expected_salary"],
                errors="coerce"
            )

            finance["paid_amount"] = pd.to_numeric(
                finance["paid_amount"],
                errors="coerce"
            )

            key = ["employee_id", "pay_period"]

            # =====================================
            # 1. MISSING PAYMENT DETECTION
            # =====================================

            missing = hr.merge(
                finance[key].drop_duplicates(),
                on=key,
                how="left",
                indicator=True
            )

            missing = missing[
                missing["_merge"] == "left_only"
            ].drop(columns=["_merge"])

            # =====================================
            # 2. UNKNOWN RECORD DETECTION
            # =====================================

            unknown = finance.merge(
                hr[key].drop_duplicates(),
                on=key,
                how="left",
                indicator=True
            )

            unknown = unknown[
                unknown["_merge"] == "left_only"
            ].drop(columns=["_merge"])

            # =====================================
            # 3. DUPLICATE PAYMENT DETECTION
            # =====================================

            duplicates = finance[
                finance.duplicated(
                    subset=key,
                    keep=False
                )
            ]

            # =====================================
            # 4. SALARY MISMATCH DETECTION
            # =====================================

            comparison = hr.merge(
                finance,
                on=key,
                how="inner"
            )

            comparison = comparison.dropna(
                subset=["expected_salary", "paid_amount"]
            )

            mismatches = comparison[
                comparison["expected_salary"]
                != comparison["paid_amount"]
            ]

            # =====================================
            # 5. STATISTICAL ANOMALY DETECTION
            # =====================================

            valid_payments = finance["paid_amount"].dropna()

            if len(valid_payments) >= 4:

                Q1 = valid_payments.quantile(0.25)
                Q3 = valid_payments.quantile(0.75)

                IQR = Q3 - Q1

                lower_limit = Q1 - (1.5 * IQR)
                upper_limit = Q3 + (1.5 * IQR)

                anomalies = finance[
                    (finance["paid_amount"] < lower_limit)
                    | (finance["paid_amount"] > upper_limit)
                ]

            else:
                anomalies = finance.iloc[0:0]

            # =====================================
            # 6. AUDIT RESULTS DASHBOARD
            # =====================================

            st.divider()
            st.header("📊 Audit Results")

            st.subheader("Statistical Anomaly Detection")

            st.metric(
                "Unusual Payments",
                len(anomalies)
            )

            st.dataframe(
                anomalies,
                width="stretch"
            )

            # =====================================
            # 7. AUDIT SUMMARY
            # =====================================

            c1, c2, c3, c4, c5 = st.columns(5)

            c1.metric("Missing Payments", len(missing))
            c2.metric("Unknown Records", len(unknown))
            c3.metric("Salary Mismatches", len(mismatches))
            c4.metric("Duplicate Records", len(duplicates))
            c5.metric("Unusual Payments", len(anomalies))

            # =====================================
            # 8. RESULT TABS
            # =====================================

            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "Missing Payments",
                "Unknown Records",
                "Salary Mismatches",
                "Duplicates",
                "Anomalies"
            ])

            with tab1:

                st.subheader("Missing Payments")
                st.dataframe(missing, width="stretch")

                st.download_button(
                    "Download Missing Payments",
                    missing.to_csv(index=False),
                    "missing_payments.csv"
                )

            with tab2:

                st.subheader("Unknown Records")
                st.dataframe(unknown, width="stretch")

                st.download_button(
                    "Download Unknown Records",
                    unknown.to_csv(index=False),
                    "unknown_records.csv"
                )

            with tab3:

                st.subheader("Salary Mismatches")
                st.dataframe(mismatches, width="stretch")

                st.download_button(
                    "Download Salary Mismatches",
                    mismatches.to_csv(index=False),
                    "salary_mismatches.csv"
                )

            with tab4:

                st.subheader("Duplicate Records")
                st.dataframe(duplicates, width="stretch")

                st.download_button(
                    "Download Duplicate Records",
                    duplicates.to_csv(index=False),
                    "duplicate_records.csv"
                )

            with tab5:

                st.subheader("Statistical Anomalies")

                st.write(
                    "Payments outside the IQR-based statistical range."
                )

                st.dataframe(anomalies, width="stretch")

                st.download_button(
                    "Download Anomalies",
                    anomalies.to_csv(index=False),
                    "anomalies.csv"
                )

            st.success("✅ Audit completed successfully!")

else:

    st.info(
        "Please upload both HR and Finance CSV files to begin."
    )
