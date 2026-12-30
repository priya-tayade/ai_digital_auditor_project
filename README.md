# AI Digital Auditor

A Streamlit web app that audits payroll by comparing **HR records** (what employees should be paid) with **Finance records** (what was actually paid). It finds errors automatically, explains each one in plain English, scores the overall risk, and uses a machine-learning model to catch errors that fixed rules miss.

> Self-learning project in Python, Pandas, NumPy and Streamlit. The Isolation Forest model is **implemented from scratch with NumPy** and cross-checked against scikit-learn.

## Why this project

Reconciling HR and Finance data by hand is slow and error-prone. Rule-based checks only find errors someone thought of in advance. This tool combines both: exact rules for known errors, and ML for unexpected ones.

## Features

- Upload HR and Finance CSV files, with a preview of each
- **Data quality report**: trims extra spaces; excludes blank, non-numeric and negative values and lists each problem row with the reason
- **Five audit checks**: missing payments, unknown records, salary mismatches, duplicate payments, statistical anomalies (IQR)
- **Machine learning anomaly detection** (Isolation Forest) on three features: amount paid, paid vs HR expected, paid vs the employee's own usual pay
- Plain-English **reason** for every flagged record, including ML flags
- **Filters** by employee ID and pay period; adjustable ML sensitivity
- **Risk score (0 to 100)** from share of records flagged and share of payroll money at risk
- Charts, a method comparison and **CSV downloads**
- **Audit history** saved in a local SQLite database, with reference numbers like `AUD-20261216-0001`, a risk-score trend and the ability to reopen any past audit
- **PDF audit report** with reference number, date, risk score, money at risk, findings chart, recommendations and the flagged employee records
- **Accounts**: sign up and log in; passwords are stored as salted PBKDF2 hashes (never plain text), accounts lock for 5 minutes after 5 failed attempts, and each user sees only their own audits and reports
- **Dashboard** home page with saved-audit statistics and a risk-score trend
- **Interactive charts** (Altair): hover for details; the paid-versus-expected scatter also zooms and pans
- **Forgiving file import**: accepts headers like `Employee ID`, comma, semicolon or tab separators, UTF-8 or Windows encodings, amounts like `50,000` or `₹45000`, and mixed upper/lower case IDs

## Screenshots

| Dashboard | Audit results |
|---|---|
| ![Dashboard](screenshots/dashboard.png) | ![Results](screenshots/results.png) |

| ML: paid vs expected | Data quality report |
|---|---|
| ![ML scatter](screenshots/ml_scatter.png) | ![Data quality](screenshots/data_quality.png) |

## Machine learning results

Tested on a generated dataset (`phase3/`) of 1,200 payroll rows with **50 errors injected on purpose** and an answer key. 36 of them are amount errors.

| Method | Flagged | Correct | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Rule: paid != expected | 20 | 20 | 1.00 | 0.56 | 0.71 |
| IQR on paid amount | 7 | 7 | 1.00 | 0.19 | 0.33 |
| **Isolation Forest** | 48 | 36 | 0.75 | **1.00** | **0.86** |

Findings:
- The rule check is exact but blind when HR and Finance are *both* wrong, so they match.
- IQR looks only at the amount, so a wrong payment of a normal-looking size goes unnoticed.
- Isolation Forest found all 36 amount errors, including all 10 "salary jump" errors the other two missed. The cost is false alarms (12 normal payments flagged), so ML flags are leads for review, not proof.
- Our own implementation matches scikit-learn on the same data (AUC 1.0 for both, score rank correlation 0.95).

## Input format

| File | Required columns |
|---|---|
| HR | `employee_id`, `pay_period`, `expected_salary` |
| Finance | `employee_id`, `pay_period`, `paid_amount` |

Headers are matched loosely (`Employee ID`, `employee_id` and `Employee-ID` all work). Sample, deliberately bad and deliberately messy Excel-style test files are in `sample_data/`. A larger dataset with an answer key is in `phase3/`.

## How to run

```bash
git clone https://github.com/priya-tayade/ai_digital_auditor_project.git
cd ai_digital_auditor_project
python -m venv .venv
.venv\Scripts\activate          # Windows
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On first launch, create an account on the login page.

Reproduce the ML experiment:

```bash
cd phase3
python ml_experiment_numpy.py
```

## Project structure

```
app.py                  Streamlit app: login, dashboard, new audit, history
isolation_forest.py     Isolation Forest implemented from scratch (NumPy)
audit_db.py             SQLite storage: audit history and user accounts
charts.py               interactive Altair charts
report_pdf.py           PDF report generator (fpdf, pure Python)
sample_data/            small sample and bad-data test files
sample_report/          an example PDF audit report (synthetic data)
phase3/                 large dataset, answer key, ML experiment scripts
```

## How the risk score works

```
score = 100 x (0.5 x min(1, flagged share / 10%)
             + 0.5 x min(1, money at risk share / 5%))
```

Under 20 is Low, under 50 is Medium, otherwise High. It is a transparent rule-based score, not an ML prediction. ML flags do not change it.

## Testing

- 18 messy-file cases (BOM, Windows encoding, semicolon and tab separators, headers with spaces, lower-case IDs, thousands separators, blank and truncated rows, binary files, empty files) all end in a correct result or a clear error message, never a crash.
- Passwords, lockout and per-user data separation are covered by automated checks.
- Performance: a 50,000-row payroll runs through file reading, all checks, the ML model, the database save and the PDF in about 1.6 seconds.

## Limitations

- The risk score thresholds (10% of records, 5% of payroll counted as the maximum) are design choices and can be tuned.
- IQR is unreliable on very small datasets; ML needs at least 30 matched records.
- Test data is synthetic. Results on real payroll would differ.
- Only CSV files are supported.
- Refreshing the browser page logs the user out (Streamlit sessions).
- Authentication is solid for a local app or demo but not production-grade: there is no password reset or email verification.
- On free hosting the SQLite file is not permanent, so saved audits can be lost when the app restarts.

## Roadmap

- [x] Phase 1: core audit checks, charts, risk score, downloads
- [x] Phase 2: input validation, filters, explanations, money-based risk score
- [x] Phase 3: Isolation Forest vs IQR vs rule, evaluated against an answer key
- [x] Risk score recalibrated for large payrolls
- [x] Phase 4: SQLite audit history
- [x] Phase 5: PDF audit report
- [x] Phase 6: accounts, interactive charts, dashboard
- [x] Phase 7 (part 1): robustness testing and bug fixes
- [ ] Phase 7 (part 2): online deployment and demo

## Tech stack

Python, Pandas, NumPy, Streamlit, Altair, SQLite, fpdf
