import io
import os
import warnings
from contextlib import closing

import numpy as np
import pandas as pd
import streamlit as st

try:
    import audit_db                                   # SQLite audit history
except ImportError:
    audit_db = None

try:
    import report_pdf                                 # PDF audit reports (fpdf)
except ImportError:
    report_pdf = None

try:
    import charts                                     # interactive Altair charts
except ImportError:
    charts = None

try:
    from isolation_forest import IsolationForest   # our own NumPy implementation
except ImportError:
    IsolationForest = None

KEYS = ["employee_id", "pay_period"]
MIN_ML_ROWS = 30
FULL_ISSUE_RATE = 0.10     # 10% of records flagged counts as maximum on that half of the score
FULL_MONEY_RATE = 0.05     # 5% of payroll at risk counts as maximum on that half
DB_PATH = os.environ.get("AUDIT_DB_PATH") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "audit_history.db")
ML_FEATURES = ["paid_amount", "pay_ratio", "vs_own_history"]


# =====================================
# DATA LOADING AND VALIDATION
# =====================================

def read_csv_robust(file):
    """Read an uploaded CSV, coping with typical Excel quirks: Windows text encodings,
    semicolon or tab separators, and rows shorter than the header."""
    data = file.getvalue() if hasattr(file, "getvalue") else file.read()
    if not data.strip():
        raise pd.errors.EmptyDataError("empty file")
    text = None
    for encoding in ("utf-8-sig", "cp1252"):          # cp1252 = Excel "CSV (Comma delimited)" on Windows
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = data.decode("latin-1")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.ParserWarning)   # never cut data off silently
            raw = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, index_col=False)
    except pd.errors.ParserWarning:
        raise ValueError("some rows have more values than the header has columns. "
                         "A comma inside a value must be wrapped in quotes.")
    if raw.shape[1] == 1:                              # maybe ; or tab separated
        raw = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False,
                          sep=None, engine="python", index_col=False)
    return raw.fillna("")


def load_and_clean(file, source, value_col):
    """Read a CSV, validate it and return (clean_df, issues_df, all_keys, raw_df)."""
    try:
        raw = read_csv_robust(file)
    except pd.errors.EmptyDataError:
        st.error(f"The {source} file is empty. Please upload a file with data.")
        st.stop()
    except Exception as e:
        st.error(f"Could not read the {source} file. Check that it is a CSV with the same number "
                 f"of columns on every row. Details: {e}")
        st.stop()

    # headers like "Employee ID" or " Paid Amount " become employee_id and paid_amount
    raw.columns = (raw.columns.astype(str).str.replace("\u00a0", " ", regex=False).str.strip()
                   .str.lower().str.replace(r"[\s\-]+", "_", regex=True))

    required = set(KEYS + [value_col])
    missing_cols = required - set(raw.columns)
    if missing_cols:
        st.error(
            f"The {source} file is missing required column(s): "
            f"{', '.join(sorted(missing_cols))}. "
            f"Required columns: {', '.join(sorted(required))}. "
            f"Columns found: {', '.join(raw.columns) or 'none'}."
        )
        st.stop()

    if raw.empty:
        st.error(f"The {source} file has column names but no data rows.")
        st.stop()

    df = raw[KEYS + [value_col]].copy()
    for col in KEYS + [value_col]:
        df[col] = df[col].str.strip()
    df["employee_id"] = df["employee_id"].str.upper()      # e101 and E101 are the same person
    df["pay_period"] = df["pay_period"].str.title()        # dec-2026 and Dec-2026 match
    df["row_number"] = df.index + 2

    # amounts such as "50,000" or "₹45000" are accepted
    numeric = pd.to_numeric(df[value_col].str.replace(r"[₹$€£,\s]", "", regex=True),
                            errors="coerce")

    conditions = [
        df["employee_id"] == "",
        df["pay_period"] == "",
        df[value_col] == "",
        ~np.isfinite(numeric),                              # text, NaN and inf
        numeric <= 0,
    ]
    labels = [
        "Blank employee_id",
        "Blank pay_period",
        "Blank value",
        "Non-numeric value",
        "Negative or zero value",
    ]
    df["issue"] = np.select(conditions, labels, default="")

    issues = df[df["issue"] != ""].rename(columns={value_col: "value"}).copy()
    issues.insert(0, "source", source)
    issues = issues[["source", "row_number", "employee_id", "pay_period", "value", "issue"]]

    clean = df[df["issue"] == ""].copy()
    clean[value_col] = numeric[clean.index]
    clean = clean[KEYS + [value_col]].reset_index(drop=True)

    all_keys = df.loc[
        (df["employee_id"] != "") & (df["pay_period"] != ""), KEYS
    ].drop_duplicates()

    return clean, issues, all_keys, raw


# =====================================
# AUDIT CHECKS
# =====================================

def run_checks(hr, finance, hr_all_keys, finance_all_keys):
    """Run the five audit checks. Returns five DataFrames and the IQR limits."""
    hr = hr.drop_duplicates(subset=KEYS, keep="first")

    duplicates = finance[finance.duplicated(subset=KEYS, keep=False)].copy()
    if not duplicates.empty:
        duplicates["times_paid"] = duplicates.groupby(KEYS)["paid_amount"].transform("size")
        duplicates = duplicates.sort_values(KEYS, kind="stable")
    else:
        duplicates["times_paid"] = pd.Series(dtype=int)

    finance_unique = finance.drop_duplicates(subset=KEYS, keep="first")

    chk = hr.merge(finance_all_keys, on=KEYS, how="left", indicator=True)
    missing = chk[chk["_merge"] == "left_only"].drop(columns="_merge")

    chk = finance_unique.merge(hr_all_keys, on=KEYS, how="left", indicator=True)
    unknown = chk[chk["_merge"] == "left_only"].drop(columns="_merge")

    both = hr.merge(finance_unique, on=KEYS, how="inner")
    both["difference"] = both["paid_amount"] - both["expected_salary"]
    mismatches = both[both["difference"] != 0]

    q1 = finance["paid_amount"].quantile(0.25)
    q3 = finance["paid_amount"].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    anomalies = finance[(finance["paid_amount"] < lower) | (finance["paid_amount"] > upper)]

    return missing, unknown, mismatches, duplicates, anomalies, (lower, upper)


def _add_reason(df, func):
    df = df.copy()
    df["reason"] = [func(r) for r in df.to_dict("records")]
    return df


def explain(missing, unknown, mismatches, duplicates, anomalies, bounds):
    """Add a plain-English 'reason' column to every flagged record."""
    lower, upper = bounds

    def why_missing(r):
        return (f"HR expected a salary of {r['expected_salary']:,.0f}, "
                f"but no payment was found in Finance.")

    def why_unknown(r):
        return (f"Finance paid {r['paid_amount']:,.0f}, but HR has no record "
                f"of this employee for this pay period.")

    def why_mismatch(r):
        d = r["difference"]
        word = "Overpaid" if d > 0 else "Underpaid"
        return (f"Expected {r['expected_salary']:,.0f} but paid {r['paid_amount']:,.0f}. "
                f"{word} by {abs(d):,.0f}.")

    def why_duplicate(r):
        return (f"Paid {int(r['times_paid'])} times for the same employee and "
                f"pay period. Only one payment is expected.")

    def why_anomaly(r):
        return (f"Paid {r['paid_amount']:,.0f}, outside the usual range of "
                f"{max(lower, 0):,.0f} to {upper:,.0f} (IQR method). Needs review, not proof of an error.")

    return (
        _add_reason(missing, why_missing),
        _add_reason(unknown, why_unknown),
        _add_reason(mismatches, why_mismatch),
        _add_reason(duplicates, why_duplicate),
        _add_reason(anomalies, why_anomaly),
    )


def apply_filters(df, ids, periods):
    if ids:
        df = df[df["employee_id"].isin(ids)]
    if periods:
        df = df[df["pay_period"].isin(periods)]
    return df


# =====================================
# RISK SCORE
# =====================================

def compute_risk(missing, unknown, mismatches, duplicates, anomalies, audited_keys, payroll):
    """Risk = 50% scaled share of records flagged + 50% scaled share of payroll money at risk."""
    flagged = pd.concat(
        [d[KEYS] for d in (missing, unknown, mismatches, duplicates, anomalies)],
        ignore_index=True,
    ).drop_duplicates()

    dup_extra = duplicates[duplicates.duplicated(subset=KEYS, keep="first")]["paid_amount"].sum()

    money = {
        "Missing payments (unpaid salary)": float(missing["expected_salary"].sum()),
        "Unknown records (paid to unknown)": float(unknown["paid_amount"].sum()),
        "Salary mismatches (difference)": float(mismatches["difference"].abs().sum()),
        "Duplicate payments (extra paid)": float(dup_extra),
    }
    money_at_risk = sum(money.values())

    audited = len(audited_keys)
    issue_rate = len(flagged) / audited if audited else 0.0
    money_rate = min(1.0, money_at_risk / payroll) if payroll else 0.0

    issue_scaled = min(1.0, issue_rate / FULL_ISSUE_RATE)
    money_scaled = min(1.0, money_rate / FULL_MONEY_RATE)
    score = int(round(100 * (0.5 * issue_scaled + 0.5 * money_scaled)))
    score = max(0, min(score, 100))
    level = "Low Risk" if score < 20 else "Medium Risk" if score < 50 else "High Risk"

    return {
        "score": score, "level": level,
        "flagged": len(flagged), "audited": audited,
        "money_at_risk": money_at_risk, "payroll": payroll,
        "issue_rate": issue_rate, "money_rate": money_rate,
        "issue_scaled": issue_scaled, "money_scaled": money_scaled,
        "money_breakdown": money,
    }


# =====================================
# MACHINE LEARNING (ISOLATION FOREST)
# =====================================

def build_ml_table(hr, finance):
    """Matched HR + Finance rows with the features the model learns from."""
    hr_u = hr.drop_duplicates(subset=KEYS, keep="first")
    fin_u = finance.drop_duplicates(subset=KEYS, keep="first")
    df = hr_u.merge(fin_u, on=KEYS, how="inner")
    if len(df) < MIN_ML_ROWS:
        return None
    df["pay_ratio"] = df["paid_amount"] / df["expected_salary"]
    df["vs_own_history"] = df["paid_amount"] / df.groupby("employee_id")["paid_amount"].transform("median")
    return df


@st.cache_data(show_spinner=False)
def score_with_ml(df, contamination):
    """Train Isolation Forest and score every row (higher score = more unusual)."""
    model = IsolationForest(n_trees=200, sample_size=256,
                            contamination=contamination, random_state=42)
    X = df[ML_FEATURES].values
    model.fit(X)
    out = df.copy()
    out["ml_score"] = model.score_samples(X)
    out["ml_flag"] = out["ml_score"] >= model.threshold_
    return out


def ml_reason(row, typical_amount):
    """Plain-English reasons why a payment looks unusual."""
    parts = []
    r = row["pay_ratio"] - 1
    if abs(r) >= 0.10:
        parts.append(f"paid {abs(r):.0%} {'more' if r > 0 else 'less'} than HR expected")
    h = row["vs_own_history"] - 1
    if abs(h) >= 0.25:
        parts.append(f"{abs(h):.0%} {'above' if h > 0 else 'below'} this employee's usual pay")
    m = row["paid_amount"] / typical_amount
    if m >= 3 or m <= 1 / 3:
        parts.append(f"{m:.1f}x the typical payment of {typical_amount:,.0f}")
    if not parts:
        parts.append("unusual combination of amount, expected salary and pay history")
    text = "; ".join(parts)
    return text[0].upper() + text[1:] + "."


# =====================================
# ACCOUNTS, DASHBOARD AND AUDIT HISTORY
# =====================================

VERSION_TEXT = "Version 8.0 - Phase 7: tougher file handling"


def file_bytes(f):
    return f.getvalue() if hasattr(f, "getvalue") else f.read()


def show_chart(chart):
    """Draw an Altair chart full width (works on older and newer Streamlit)."""
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def inject_css():
    st.markdown(
        """
        <style>
        [data-testid="stMetric"] {
            background: rgba(120, 130, 160, 0.10);
            border: 1px solid rgba(120, 130, 160, 0.25);
            padding: 12px 16px;
            border-radius: 10px;
        }
        .block-container { padding-top: 2rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_login():
    st.title("📊 AI Digital Auditor")
    st.caption(f"Automated HR and Finance data auditing  |  {VERSION_TEXT}")
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        with closing(audit_db.connect(DB_PATH)) as conn:
            no_accounts = audit_db.count_users(conn) == 0
        if no_accounts:
            st.info("No accounts exist yet. Create the first account in the second tab. "
                    "Any audits already saved on this computer will be assigned to it.")
        tab_in, tab_up = st.tabs(["Log in", "Create account"])
        with tab_in:
            with st.form("login_form"):
                username = st.text_input("Username", key="login_user")
                password = st.text_input("Password", type="password", key="login_pass")
                submitted = st.form_submit_button("Log in", type="primary")
            if submitted:
                with closing(audit_db.connect(DB_PATH)) as conn:
                    user, message = audit_db.verify_user(conn, username, password)
                if user:
                    st.session_state["user"] = user
                    st.rerun()
                else:
                    st.error(message)
        with tab_up:
            with st.form("signup_form"):
                new_user = st.text_input("Choose a username", key="signup_user")
                new_pass = st.text_input("Choose a password (at least 8 characters)",
                                         type="password", key="signup_pass")
                confirm = st.text_input("Confirm password", type="password", key="signup_confirm")
                created = st.form_submit_button("Create account")
            st.caption("Passwords are stored as salted hashes, never as plain text.")
            if created:
                if new_pass != confirm:
                    st.error("The two passwords do not match.")
                else:
                    with closing(audit_db.connect(DB_PATH)) as conn:
                        user, message = audit_db.create_user(conn, new_user, new_pass)
                    if user:
                        st.session_state["user"] = user
                        st.rerun()
                    else:
                        st.error(message)


def render_pdf_button(reference, key, user_id):
    """Build the PDF for a saved audit and offer it for download."""
    if report_pdf is None:
        st.info("PDF export needs the fpdf library. Install it with: python -m pip install fpdf")
        return
    try:
        with closing(audit_db.connect(DB_PATH)) as conn:
            audit, findings = audit_db.load_report_inputs(conn, reference, user_id)
        pdf_bytes = report_pdf.build_report(audit, findings)
    except Exception as e:
        st.error(f"Could not build the PDF report: {e}")
        return
    st.download_button("📄 Download PDF report", pdf_bytes,
                       file_name=f"{reference}_audit_report.pdf",
                       mime="application/pdf", key=key)


def render_dashboard(user):
    st.title(f"🏠 Welcome, {user['username']}")
    st.caption("A summary of the audits you have saved.")

    with closing(audit_db.connect(DB_PATH)) as conn:
        audits = audit_db.list_audits(conn, user["id"])

    if audits.empty:
        st.info("You have no saved audits yet.")
        st.markdown(
            "**Get started**\n"
            "1. Open **New Audit** in the sidebar.\n"
            "2. Upload an HR file and a Finance file (CSV).\n"
            "3. Click **Run Audit**, then **Save this audit to history**."
        )
        st.caption("Sample files are in the sample_data and phase3 folders of the project.")
        return

    latest = audits.iloc[0]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Saved audits", len(audits))
    d2.metric("Latest risk score", f"{int(latest['risk_score'])}/100")
    d3.metric("Latest classification", latest["risk_level"])
    d4.metric("Money at risk (latest)", f"{latest['money_at_risk']:,.0f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Risk score over time")
        if len(audits) >= 2:
            show_chart(charts.risk_trend(audits))
        else:
            st.caption("Save at least two audits to see a trend.")
    with right:
        st.subheader(f"Latest audit: {latest['reference']}")
        summary = pd.DataFrame({
            "Issue Category": ["Missing Payments", "Unknown Records", "Salary Mismatches",
                               "Duplicate Records", "Unusual Payments"],
            "Records Detected": [int(latest["missing"]), int(latest["unknown"]), int(latest["mismatches"]),
                                 int(latest["duplicates"]), int(latest["anomalies"])],
        })
        show_chart(charts.findings_bar(summary))

    st.subheader("Recent audits")
    recent = audits[["reference", "created_at", "hr_file", "finance_file", "risk_score", "risk_level"]].head(5)
    st.dataframe(recent, width="stretch", hide_index=True)
    st.caption("Open Audit History to see every flagged record or download a PDF report.")


def render_history(user):
    st.title("📜 Audit History")
    st.caption("Audits you saved from the New Audit page. Stored on this computer in audit_history.db.")

    with closing(audit_db.connect(DB_PATH)) as conn:
        audits = audit_db.list_audits(conn, user["id"])
        if audits.empty:
            st.info("No saved audits yet. Run an audit on the New Audit page and click "
                    "'Save this audit to history'.")
            return

        h1, h2, h3 = st.columns(3)
        h1.metric("Saved audits", len(audits))
        h2.metric("Latest risk score", f"{int(audits.iloc[0]['risk_score'])}/100")
        h3.metric("Highest risk score", f"{int(audits['risk_score'].max())}/100")

        if len(audits) >= 2:
            st.subheader("Risk score over time")
            show_chart(charts.risk_trend(audits))

        st.subheader("All saved audits")
        show = audits[["reference", "created_at", "hr_file", "finance_file", "missing", "unknown",
                       "mismatches", "duplicates", "anomalies", "ml_flagged", "risk_score", "risk_level"]]
        st.dataframe(show, width="stretch", hide_index=True)

        st.subheader("Open a saved audit")
        ref = st.selectbox("Audit reference", audits["reference"].tolist())
        audit = audit_db.get_audit(conn, ref, user["id"])
        findings = audit_db.get_findings(conn, audit["id"])

        st.write(f"**{audit['reference']}** saved on {audit['created_at']}. "
                 f"Files: {audit['hr_file']} and {audit['finance_file']}. "
                 f"Filters: {audit['filters']}. ML sensitivity: {audit['ml_sensitivity']}%.")

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Risk score", f"{audit['risk_score']}/100")
        d2.metric("Risk classification", audit["risk_level"])
        d3.metric("Money at risk", f"{audit['money_at_risk']:,.0f}")
        d4.metric("Invalid rows excluded", audit["invalid_rows"])
        render_pdf_button(audit["reference"], key=f"pdf_hist_{audit['reference']}", user_id=user["id"])

        cats = [c for c in audit_db.CATEGORY_ORDER if c in set(findings["category"])]
        if not cats:
            st.info("This audit had no flagged records.")
        else:
            tabs = st.tabs(cats)
            for tab, cat in zip(tabs, cats):
                with tab:
                    part = findings[findings["category"] == cat].drop(columns="category")
                    part = part.dropna(axis=1, how="all")
                    st.dataframe(part, width="stretch", hide_index=True)
                    st.download_button(
                        f"Download {cat}",
                        part.to_csv(index=False).encode("utf-8"),
                        file_name=f"{audit['reference']}_{cat.replace(' ', '_').lower()}.csv",
                        mime="text/csv",
                        key=f"hist_dl_{audit['reference']}_{cat}",
                    )

        with st.expander("Delete this audit"):
            confirm = st.checkbox(f"Yes, permanently delete {ref}", key=f"confirm_{ref}")
            if st.button("Delete audit", key=f"delete_{ref}") and confirm:
                audit_db.delete_audit(conn, ref, user["id"])
                st.success(f"{ref} deleted.")
                st.rerun()


# === UI ===
# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(page_title="AI Digital Auditor", page_icon="📊", layout="wide")

inject_css()

if audit_db is None or charts is None:
    st.error("Required files are missing. audit_db.py and charts.py must be in the same folder as this app.")
    st.stop()

if "user" not in st.session_state:
    render_login()
    st.stop()
user = st.session_state["user"]

st.sidebar.title("📊 AI Digital Auditor")
st.sidebar.write(f"Signed in as **{user['username']}**")
if st.sidebar.button("Log out"):
    st.session_state.clear()
    st.rerun()
st.sidebar.caption(VERSION_TEXT)
st.sidebar.divider()
page = st.sidebar.radio("Go to", ["🏠 Dashboard", "🔍 New Audit", "📜 Audit History"],
                        label_visibility="collapsed")
st.sidebar.divider()

if page == "🏠 Dashboard":
    render_dashboard(user)
    st.stop()
if page == "📜 Audit History":
    render_history(user)
    st.stop()

st.title("🔍 New Audit")
st.write("Compare HR records with Finance payments and look for errors.")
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

    hr, hr_issues, hr_all_keys, hr_raw = load_and_clean(hr_file, "HR", "expected_salary")
    finance, fin_issues, fin_all_keys, fin_raw = load_and_clean(
        finance_file, "Finance", "paid_amount"
    )

    st.success("Both datasets uploaded and read successfully!")

    with st.expander("Preview HR Dataset"):
        st.dataframe(hr_raw, width="stretch")
    with st.expander("Preview Finance Dataset"):
        st.dataframe(fin_raw, width="stretch")

    # ---- Sidebar filters ----
    all_keys = pd.concat([hr_all_keys, fin_all_keys], ignore_index=True).drop_duplicates()
    st.sidebar.header("🔎 Filters")
    st.sidebar.caption("Leave empty to include everything.")
    sel_ids = st.sidebar.multiselect("Employee ID", sorted(all_keys["employee_id"].unique()))
    sel_periods = st.sidebar.multiselect("Pay period", sorted(all_keys["pay_period"].unique()))

    st.sidebar.header("🤖 Machine Learning")
    ml_pct = st.sidebar.slider("Expected % of unusual payments", 1, 10, 4,
                               help="Higher = flags more payments (more false alarms, fewer misses).")

    if st.button("🔍 Run Audit", type="primary"):
        st.session_state["audited"] = True

    if st.session_state["audited"]:

        # =====================================
        # DATA QUALITY REPORT
        # =====================================

        issues = pd.concat([hr_issues, fin_issues], ignore_index=True)

        st.divider()
        st.header("🧹 Data Quality Report")

        q1, q2, q3 = st.columns(3)
        q1.metric("HR rows read", len(hr_raw))
        q2.metric("Finance rows read", len(fin_raw))
        q3.metric("Invalid rows excluded", len(issues))
        st.caption("Extra spaces around IDs, periods and amounts are trimmed automatically.")

        if issues.empty:
            st.success("No data quality problems found.")
        else:
            st.warning(
                f"{len(issues)} row(s) had problems and were left out of the audit. "
                "Fix them in the source file and upload again."
            )
            st.dataframe(issues, width="stretch", hide_index=True)
            st.download_button(
                "Download Data Quality Issues",
                issues.to_csv(index=False).encode("utf-8"),
                file_name="data_quality_issues.csv",
                mime="text/csv",
                key="download_dq",
            )

        if hr.empty or finance.empty:
            st.error("No valid rows are left to audit in one of the files.")
            st.stop()

        # =====================================
        # AUDIT CHECKS, EXPLANATIONS, FILTERS
        # =====================================

        results = run_checks(hr, finance, hr_all_keys, fin_all_keys)
        missing, unknown, mismatches, duplicates, anomalies = explain(*results)

        missing = apply_filters(missing, sel_ids, sel_periods)
        unknown = apply_filters(unknown, sel_ids, sel_periods)
        mismatches = apply_filters(mismatches, sel_ids, sel_periods)
        duplicates = apply_filters(duplicates, sel_ids, sel_periods)
        anomalies = apply_filters(anomalies, sel_ids, sel_periods)

        audited_keys = apply_filters(all_keys, sel_ids, sel_periods)
        payroll = float(
            apply_filters(hr.drop_duplicates(subset=KEYS), sel_ids, sel_periods)["expected_salary"].sum()
        )

        st.divider()
        st.header("📋 Audit Results")
        if sel_ids or sel_periods:
            st.info("Filters are active: results below cover the selected employees and periods only.")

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
                "Missing Payments", "Unknown Records", "Salary Mismatches",
                "Duplicate Records", "Unusual Payments",
            ],
            "Records Detected": [
                len(missing), len(unknown), len(mismatches),
                len(duplicates), len(anomalies),
            ],
        })

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.subheader("Audit Issues by Category")
            show_chart(charts.findings_bar(audit_summary))
        with chart_col2:
            st.subheader("Audit Findings Summary")
            st.dataframe(audit_summary, width="stretch", hide_index=True)
            st.metric("Total Flagged Rows", int(audit_summary["Records Detected"].sum()))

        # =====================================
        # AUDIT RISK ASSESSMENT
        # =====================================

        risk = compute_risk(missing, unknown, mismatches, duplicates, anomalies, audited_keys, payroll)

        st.divider()
        st.header("🛡️ Audit Risk Assessment")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Audit Risk Score", f"{risk['score']}/100")
        r2.metric("Risk Classification", risk["level"])
        r3.metric("Records Flagged", f"{risk['flagged']} of {risk['audited']}")
        r4.metric("Money at Risk", f"{risk['money_at_risk']:,.0f}")
        st.progress(risk["score"] / 100)

        st.caption(
            "Score = 50% (share of records flagged, where 10% or more is the maximum) + "
            "50% (share of payroll money at risk, where 5% or more is the maximum). "
            "Under 20 is Low, under 50 is Medium, otherwise High. "
            "Unusual payments count as flagged records but not as money at risk. "
            "This is a rule-based score, not an AI prediction."
        )

        with st.expander("How is the money at risk calculated?"):
            breakdown = pd.DataFrame({
                "Category": list(risk["money_breakdown"].keys()),
                "Amount": list(risk["money_breakdown"].values()),
            })
            st.dataframe(breakdown, width="stretch", hide_index=True)
            show_chart(charts.money_bar(breakdown))
            st.write(
                f"Total payroll audited: **{risk['payroll']:,.0f}**. "
                f"Records flagged: **{risk['issue_rate']:.1%}** (counts {risk['issue_scaled']:.0%} of maximum). "
                f"Payroll at risk: **{risk['money_rate']:.1%}** (counts {risk['money_scaled']:.0%} of maximum)."
            )

        # =====================================
        # MACHINE LEARNING ANOMALY DETECTION
        # =====================================

        st.divider()
        st.header("🤖 Machine Learning Anomaly Detection")
        ml_flagged = None
        ml_findings = None

        if IsolationForest is None:
            st.error("isolation_forest.py was not found. Put it in the same folder as this app file.")
        else:
            ml_df = build_ml_table(hr, finance)
            if ml_df is None:
                st.info(
                    f"Machine learning needs at least {MIN_ML_ROWS} matched employee-period "
                    "records. This dataset is too small, so only the statistical (IQR) check is used."
                )
            else:
                scored = score_with_ml(ml_df, ml_pct / 100)
                lower, upper = results[5]
                typical = float(scored["paid_amount"].median())
                scored["rule_flag"] = scored["paid_amount"] != scored["expected_salary"]
                scored["iqr_flag"] = (scored["paid_amount"] < lower) | (scored["paid_amount"] > upper)
                scored = apply_filters(scored, sel_ids, sel_periods)
                ml_flagged = int(scored["ml_flag"].sum())

                ml_only = scored["ml_flag"] & ~scored["rule_flag"] & ~scored["iqr_flag"]

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Payments analysed", len(scored))
                m2.metric("Flagged by ML", int(scored["ml_flag"].sum()))
                m3.metric("Flagged by rule", int(scored["rule_flag"].sum()))
                m4.metric("Flagged by IQR", int(scored["iqr_flag"].sum()))
                m5.metric("Found only by ML", int(ml_only.sum()),
                          help="Flagged by ML but missed by both the rule check and IQR.")

                st.caption(
                    "The model learns from three features: the amount paid, paid versus HR expected, "
                    "and paid versus that employee's own usual pay. ML flags are leads for review, "
                    "not proof of errors. They do not change the risk score."
                )

                cmp_df = pd.DataFrame({
                    "Method": ["Rule (paid != expected)", "IQR (amount only)", "Isolation Forest (ML)"],
                    "Payments flagged": [int(scored["rule_flag"].sum()),
                                         int(scored["iqr_flag"].sum()),
                                         int(scored["ml_flag"].sum())],
                })
                cc1, cc2 = st.columns(2)
                with cc1:
                    st.subheader("Method comparison")
                    show_chart(charts.method_bar(cmp_df))
                with cc2:
                    st.subheader("Most unusual payments")
                    flagged = scored[scored["ml_flag"]].sort_values("ml_score", ascending=False).copy()
                    if flagged.empty:
                        st.info("The ML model flagged nothing in the current selection.")
                    else:
                        flagged["Why it looks unusual"] = [ml_reason(r, typical) for r in flagged.to_dict("records")]
                        flagged["ml_score"] = flagged["ml_score"].round(3)
                        flagged["Caught by rule"] = np.where(flagged["rule_flag"], "Yes", "No")
                        flagged["Caught by IQR"] = np.where(flagged["iqr_flag"], "Yes", "No")
                        ml_table = flagged[KEYS + ["expected_salary", "paid_amount", "ml_score",
                                                   "Caught by rule", "Caught by IQR", "Why it looks unusual"]]
                        st.dataframe(ml_table.head(10), width="stretch", hide_index=True)
                        st.caption("Showing the 10 highest scores. Download for the full list.")
                        ml_findings = flagged[KEYS + ["expected_salary", "paid_amount", "ml_score"]].copy()
                        ml_findings["reason"] = flagged["Why it looks unusual"]

                st.subheader("Paid versus expected")
                st.caption("Each dot is one payment. Dots on the dotted line were paid exactly what HR "
                           "expected. Hover for details, scroll to zoom, drag to move.")
                show_chart(charts.ml_scatter(scored))

                if not flagged.empty:
                    st.download_button(
                        "Download ML Anomalies",
                        ml_table.to_csv(index=False).encode("utf-8"),
                        file_name="ml_anomalies.csv",
                        mime="text/csv",
                        key="download_ml",
                    )

        # =====================================
        # DETAILED REPORTS
        # =====================================

        st.divider()
        st.header("🗂️ Detailed Audit Reports")
        st.caption("Every flagged record includes a plain-English reason.")

        tabs = st.tabs([
            "Missing Payments", "Unknown Records", "Salary Mismatches",
            "Duplicates", "Anomalies",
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
                    st.dataframe(data, width="stretch", hide_index=True)
                st.download_button(
                    f"Download {name}",
                    data.to_csv(index=False).encode("utf-8"),
                    file_name=filename,
                    mime="text/csv",
                    key=f"download_{filename}",
                )

        # =====================================
        # SAVE TO HISTORY AND PDF REPORT
        # =====================================

        st.divider()
        st.header("💾 Save and Export")
        st.caption("Saving stores this audit in audit_history.db and gives it a reference number. "
                   "A saved audit can be exported as a PDF report.")

        if audit_db is None:
            st.error("audit_db.py was not found next to this app, or SQLite could not be loaded.")
        else:
            filters_text = (
                f"Employees: {', '.join(sel_ids) if sel_ids else 'all'}; "
                f"Periods: {', '.join(sel_periods) if sel_periods else 'all'}"
            )
            fingerprint = audit_db.make_fingerprint(
                user["id"], file_bytes(hr_file), file_bytes(finance_file), filters_text, ml_pct)

            saved_ref = None
            try:
                with closing(audit_db.connect(DB_PATH)) as conn:
                    saved_ref = audit_db.find_by_fingerprint(conn, fingerprint)
            except Exception as e:
                st.error(f"Could not open the audit database: {e}")

            if saved_ref is not None:
                st.success(f"Saved as {saved_ref}. You can also open it from Audit History in the sidebar.")
                render_pdf_button(saved_ref, key="pdf_new", user_id=user["id"])
            elif st.button("Save this audit to history", key="save_audit"):
                dq_findings = issues[["employee_id", "pay_period"]].copy()
                dq_findings["reason"] = [
                    f"{r['source']} row {r['row_number']}: {r['issue']} (value '{r['value']}')"
                    for r in issues.to_dict("records")
                ]
                findings = {
                    "Missing Payments": missing,
                    "Unknown Records": unknown,
                    "Salary Mismatches": mismatches,
                    "Duplicates": duplicates,
                    "Anomalies (IQR)": anomalies,
                    "Data Quality Issues": dq_findings,
                }
                if ml_findings is not None:
                    findings["ML Anomalies"] = ml_findings

                meta = {
                    "hr_file": getattr(hr_file, "name", "HR file"),
                    "finance_file": getattr(finance_file, "name", "Finance file"),
                    "hr_rows": len(hr_raw), "finance_rows": len(fin_raw), "invalid_rows": len(issues),
                    "missing": len(missing), "unknown": len(unknown), "mismatches": len(mismatches),
                    "duplicates": len(duplicates), "anomalies": len(anomalies), "ml_flagged": ml_flagged,
                    "risk_score": risk["score"], "risk_level": risk["level"],
                    "money_at_risk": risk["money_at_risk"], "payroll": risk["payroll"],
                    "filters": filters_text, "ml_sensitivity": ml_pct, "fingerprint": fingerprint,
                    "records_flagged": risk["flagged"], "records_audited": risk["audited"],
                    "user_id": user["id"],
                }
                try:
                    with closing(audit_db.connect(DB_PATH)) as conn:
                        audit_db.save_audit(conn, meta, findings)
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not save the audit: {e}")

        st.success("Audit completed successfully!")

else:
    st.info("Upload both the HR and Finance CSV files to begin.")
