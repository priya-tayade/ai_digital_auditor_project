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
st.caption("Version 2.0 - includes Visual Analytics and Audit Risk Score")
st.divider()

# =====================================
# DATASET UPLOAD
# =====================================

st.header("📂 Upload Datasets")

col1, col2 = st.columns(2)

with col1:
    hr_file = st.file_uploader("Upload HR Dataset", type=["csv"], key="hr")

with col2:
    finance_file = st.file_uploader("Upload Finance Dataset", type=["csv"], key="finance")

if "audited" not in st.session_state:
    st.session_state["audited"] = False

if hr_file and finance_file:

    hr = pd.read_csv(hr_file)
    finance = pd.read_csv(finance_file)

    required_hr = {"employee_id", "pay_period", "expected_salary"}
    required_finance = {"employee_id", "pay_period", "paid_amount"}

    if not required_hr.issubset(hr.columns):
        st.error("HR file is missing required columns: employee_id, pay_period, expected_salary")
        st.stop()

    if not required_finance.issubset(finance.columns):
        st.error("Finance file is missing required columns: employee_id, pay_period, paid_amount")
        st.stop()

    st.success("Both datasets uploaded successfully!")

    with st.expander("Preview HR Dataset"):
        st.dataframe(hr, width="stretch")

    with st.expander("Preview Finance Dataset"):
        st.dataframe(finance, width="stretch")

    if st.button("🔍 Run Audit", type="primary"):
        st.session_state["audited"] = True

    if st.session_state["audited"]:

        keys = ["employee_id", "pay_period"]

        # =====================================
        # AUDIT LOGIC
        # =====================================

        # Duplicate payments (all rows involved in a duplicate)
        duplicates = finance[finance.duplicated(subset=keys, keep=False)]

        # Use one record per employee and period for the comparisons
        finance_unique = finance.drop_duplicates(subset=keys, keep="first")

        # Missing payments: in HR but not in Finance
        hr_check = hr.merge(finance_unique[keys], on=keys, how="left", indicator=True)
        missing = hr_check[hr_check["_merge"] == "left_only"].drop(columns="_merge")

        # Unknown records: in Finance but not in HR
        fin_check = finance_unique.merge(hr[keys].drop_duplicates(), on=keys, how="left", indicator=True)
        unknown = fin_check[fin_check["_merge"] == "left_only"].drop(columns="_merge")

        # Salary mismatches
        comparison = hr.merge(finance_unique, on=keys, how="inner")
        mismatches = comparison[comparison["expected_salary"] != comparison["paid_amount"]]

        # Statistical anomalies (IQR method)
        Q1 = finance["paid_amount"].quantile(0.25)
        Q3 = finance["paid_amount"].quantile(0.75)
        IQR = Q3 - Q1
        lower_limit = Q1 - 1.5 * IQR
        upper_limit = Q3 + 1.5 * IQR

        anomalies = finance[
            (finance["paid_amount"] < lower_limit) |
            (finance["paid_amount"] > upper_limit)
        ]

        # =====================================
        # SUMMARY METRICS
        # =====================================

        st.divider()
        st.header("📋 Audit Results")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Missing Payments", len(missing))
        c2.metric("Unknown Records", len(unknown))
        c3.metric("Salary Mismatches", len(mismatches))
        c4.metric("Duplicate Records", len(duplicates))
        c5.metric("Unusual Payments", len(anomalies))

        # =====================================
        # VISUAL ANALYTICS
        # =====================================

        st.divider()
        st.header("📈 Visual Audit Analytics")

        audit_summary = pd.DataFrame({
            "Issue Category": [
                "Missing Payments",
                "Unknown Records",
                "Salary Mismatches",
                "Duplicate Records",
                "Unusual Payments",
            ],
            "Records Detected": [
                len(missing),
                len(unknown),
                len(mismatches),
                len(duplicates),
                len(anomalies),
            ],
        })

        total_findings = int(audit_summary["Records Detected"].sum())

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.subheader("Audit Issues by Category")
            st.bar_chart(audit_summary.set_index("Issue Category"))

        with chart_col2:
            st.subheader("Audit Findings Summary")
            st.dataframe(audit_summary, width="stretch", hide_index=True)
            st.metric("Total Flagged Records", total_findings)

        # =====================================
        # AUDIT RISK SCORE
        # =====================================

        risk_points = (
            len(missing) * 20
            + len(unknown) * 15
            + len(mismatches) * 25
            + len(duplicates) * 10
            + len(anomalies) * 20
        )

        risk_score = min(risk_points, 100)

        if risk_score < 20:
            risk_level = "Low Risk"
        elif risk_score < 50:
            risk_level = "Medium Risk"
        else:
            risk_level = "High Risk"

        st.divider()
        st.header("🛡️ Audit Risk Assessment")

        risk_col1, risk_col2 = st.columns(2)
        risk_col1.metric("Audit Risk Score", f"{risk_score}/100")
        risk_col2.metric("Risk Classification", risk_level)

        st.progress(risk_score / 100)
        st.caption(
            "Rule-based score: missing payment = 20, unknown record = 15, "
            "salary mismatch = 25, duplicate row = 10, unusual payment = 20 "
            "(capped at 100). This is not an AI prediction."
        )

        # =====================================
        # DETAILED REPORTS WITH DOWNLOADS
        # =====================================

        st.divider()
        st.header("🗂️ Detailed Audit Reports")

        tabs = st.tabs([
            "Missing Payments",
            "Unknown Records",
            "Salary Mismatches",
            "Duplicates",
            "Anomalies",
        ])

        reports = [
            ("Missing Payments", missing, "missing_payments.csv"),
            ("Unknown Records", unknown, "unknown_records.csv"),
            ("Salary Mismatches", mismatches, "salary_mismatches.csv"),
            ("Duplicates", duplicates, "duplicate_records.csv"),
            ("Anomalies", anomalies, "anomalies.csv"),
        ]

        for tab, (name, data, filename) in zip(tabs, reports):
            with tab:
                st.subheader(name)
                if data.empty:
                    st.info("No issues found in this category.")
                else:
                    st.dataframe(data, width="stretch")
                st.download_button(
                    f"Download {name}",
                    data.to_csv(index=False).encode("utf-8"),
                    file_name=filename,
                    mime="text/csv",
                    key=f"download_{filename}",
                )

        st.success("Audit completed successfully!")

else:
    st.info("Upload both the HR and Finance CSV files to begin.")
# AI Digital Auditor - Project Update