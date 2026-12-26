"""PDF audit report generator. Pure Python (fpdf 1.7.2, no compiled files).

build_report(audit, findings) -> bytes
  audit    : dict (one row of the audits table)
  findings : dict {category: DataFrame} with columns
             employee_id, pay_period, expected_salary, paid_amount, ml_score, reason
"""
import pandas as pd
from fpdf import FPDF

NAVY = (24, 42, 76)
GREY = (95, 95, 95)
LIGHT = (240, 243, 248)
LINE = (190, 195, 205)
LEVEL_COLORS = {"Low Risk": (46, 139, 87), "Medium Risk": (224, 146, 24), "High Risk": (196, 48, 48)}
MAX_ROWS = 30
KEYS = ["employee_id", "pay_period"]

COLUMN_SPECS = {
    "Missing Payments": [("Employee", "employee_id", 22, "L"), ("Period", "pay_period", 24, "L"),
                         ("Expected", "expected_salary", 26, "R"), ("Reason", "reason", 118, "L")],
    "Unknown Records": [("Employee", "employee_id", 22, "L"), ("Period", "pay_period", 24, "L"),
                        ("Paid", "paid_amount", 26, "R"), ("Reason", "reason", 118, "L")],
    "Salary Mismatches": [("Employee", "employee_id", 22, "L"), ("Period", "pay_period", 24, "L"),
                          ("Expected", "expected_salary", 24, "R"), ("Paid", "paid_amount", 24, "R"),
                          ("Reason", "reason", 96, "L")],
    "Duplicates": [("Employee", "employee_id", 22, "L"), ("Period", "pay_period", 24, "L"),
                   ("Paid", "paid_amount", 26, "R"), ("Reason", "reason", 118, "L")],
    "Anomalies (IQR)": [("Employee", "employee_id", 22, "L"), ("Period", "pay_period", 24, "L"),
                        ("Paid", "paid_amount", 26, "R"), ("Reason", "reason", 118, "L")],
    "ML Anomalies": [("Employee", "employee_id", 20, "L"), ("Period", "pay_period", 22, "L"),
                     ("Expected", "expected_salary", 22, "R"), ("Paid", "paid_amount", 22, "R"),
                     ("Score", "ml_score", 14, "R"), ("Reason", "reason", 90, "L")],
    "Data Quality Issues": [("Employee", "employee_id", 22, "L"), ("Period", "pay_period", 24, "L"),
                            ("Issue", "reason", 144, "L")],
}
SECTION_ORDER = ["Missing Payments", "Unknown Records", "Salary Mismatches", "Duplicates",
                 "Anomalies (IQR)", "ML Anomalies", "Data Quality Issues"]


# ---------- small helpers ----------

def clean(text):
    """fpdf's built-in fonts only support Latin-1, so replace anything else."""
    s = "" if text is None else str(text)
    for a, b in {"\u2014": "-", "\u2013": "-", "\u2019": "'", "\u2018": "'",
                 "\u201c": '"', "\u201d": '"', "\u00d7": "x", "\u2022": "-"}.items():
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


def money(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    return "" if v != v else f"{v:,.0f}"


def fmt(key, v):
    if v is None or (isinstance(v, float) and v != v):
        return ""
    if key in ("expected_salary", "paid_amount"):
        return money(v)
    if key == "ml_score":
        return f"{float(v):.3f}"
    return clean(v)


def _get(findings, name):
    df = findings.get(name)
    return df if df is not None else pd.DataFrame(
        columns=["employee_id", "pay_period", "expected_salary", "paid_amount", "ml_score", "reason"])


def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce") if col in df and len(df) else pd.Series(dtype=float)


# ---------- numbers derived from the saved findings ----------

def money_breakdown(findings):
    missing, unknown = _get(findings, "Missing Payments"), _get(findings, "Unknown Records")
    mism, dup = _get(findings, "Salary Mismatches"), _get(findings, "Duplicates")
    diff = (_num(mism, "paid_amount") - _num(mism, "expected_salary"))
    dup_extra = dup[dup.duplicated(subset=KEYS, keep="first")] if len(dup) else dup
    return {
        "Missing payments (salary not paid)": float(_num(missing, "expected_salary").sum()),
        "Unknown records (paid to IDs not in HR)": float(_num(unknown, "paid_amount").sum()),
        "Salary mismatches (total difference)": float(diff.abs().sum()),
        "Duplicate payments (extra amount paid)": float(_num(dup_extra, "paid_amount").sum()),
    }


def recommendations(audit, findings):
    level, score = audit.get("risk_level", ""), audit.get("risk_score", 0)
    recs = []
    lead = {"High Risk": "Treat this audit as a priority and review the findings before the next payroll run.",
            "Medium Risk": "Review the findings in this payroll cycle.",
            "Low Risk": "Findings are limited; routine follow-up is enough."}.get(level, "")
    recs.append(f"Overall risk is {level} ({score}/100). {lead}".strip())

    missing, unknown = _get(findings, "Missing Payments"), _get(findings, "Unknown Records")
    mism, dup = _get(findings, "Salary Mismatches"), _get(findings, "Duplicates")
    ml, iqr = _get(findings, "ML Anomalies"), _get(findings, "Anomalies (IQR)")
    mb = money_breakdown(findings)

    if len(missing):
        recs.append(f"Missing payments: {len(missing)} employee-period record(s) with {money(mb['Missing payments (salary not paid)'])} "
                    "in salary not found in Finance. Confirm with payroll and pay any amounts owed.")
    if len(unknown):
        recs.append(f"Unknown records: {len(unknown)} payment(s) totalling {money(mb['Unknown records (paid to IDs not in HR)'])} "
                    "went to employee IDs that HR does not list for that period. Verify these people exist before any further "
                    "payment, and check for HR omissions or ghost-employee risk.")
    if len(mism):
        d = _num(mism, "paid_amount") - _num(mism, "expected_salary")
        recs.append(f"Salary mismatches: {len(mism)} record(s). Overpaid by {money(d[d > 0].sum())} across {int((d > 0).sum())} record(s) "
                    f"(consider recovery); underpaid by {money(-d[d < 0].sum())} across {int((d < 0).sum())} record(s) (correct and pay the shortfall).")
    if len(dup):
        groups = len(dup.drop_duplicates(subset=KEYS))
        recs.append(f"Duplicate payments: {len(dup)} rows in {groups} employee-period group(s); "
                    f"{money(mb['Duplicate payments (extra amount paid)'])} was paid more than once. Recover it and check the payment run for double submission.")
    if len(ml) or len(iqr):
        recs.append(f"Unusual payments: {len(iqr)} flagged by the statistical (IQR) check and {len(ml)} by the machine-learning model. "
                    "Review the highest scores manually. These are leads for review, not proof of error.")
    inv = audit.get("invalid_rows") or 0
    if inv:
        recs.append(f"Data quality: {inv} row(s) were excluded because of blank, non-numeric or negative values. "
                    "Correct them in the source files and run the audit again.")
    if len(recs) == 1:
        recs.append("No issues were found by the checks performed.")
    return recs


# ---------- PDF class ----------

class AuditPDF(FPDF):
    def __init__(self, reference):
        super().__init__("P", "mm", "A4")
        self.reference = reference
        self.alias_nb_pages()
        self.set_margins(10, 18, 10)
        self.set_auto_page_break(True, 16)
        self.set_draw_color(*LINE)

    def header(self):
        self.set_fill_color(*NAVY)
        self.rect(0, 0, 210, 12, "F")
        self.set_xy(10, 3)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 10)
        self.cell(120, 6, "AI Digital Auditor - Payroll Audit Report")
        self.set_font("Helvetica", "", 9)
        self.cell(70, 6, clean(self.reference), 0, 0, "R")
        self.set_text_color(0, 0, 0)
        self.set_xy(10, 18)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*GREY)
        self.cell(0, 6, f"Page {self.page_no()}/{{nb}}", 0, 0, "C")
        self.set_text_color(0, 0, 0)

    def section(self, title):
        if self.get_y() > self.page_break_trigger - 30:
            self.add_page()
        self.ln(4)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(*NAVY)
        self.cell(0, 7, clean(title), 0, 1)
        self.set_draw_color(*NAVY)
        self.line(10, self.get_y(), 200, self.get_y())
        self.set_draw_color(*LINE)
        self.set_text_color(0, 0, 0)
        self.ln(2)

    def wrap(self, text, width):
        words, lines, cur = clean(text).split(" "), [], ""
        for w in words:
            test = (cur + " " + w).strip()
            if self.get_string_width(test) <= width:
                cur = test
                continue
            if cur:
                lines.append(cur)
            while self.get_string_width(w) > width and len(w) > 1:   # very long word
                cut = len(w)
                while cut > 1 and self.get_string_width(w[:cut]) > width:
                    cut -= 1
                lines.append(w[:cut])
                w = w[cut:]
            cur = w
        lines.append(cur)
        return lines

    def table(self, spec, df, cap=MAX_ROWS):
        line_h = 4.2

        def header_row():
            self.set_font("Helvetica", "B", 8)
            self.set_fill_color(*NAVY)
            self.set_text_color(255, 255, 255)
            for title, _, w, _ in spec:
                self.cell(w, 6, clean(title), 1, 0, "L", True)
            self.ln(6)
            self.set_text_color(0, 0, 0)
            self.set_font("Helvetica", "", 8)

        header_row()
        for i, row in enumerate(df.head(cap).to_dict("records")):
            cells = [self.wrap(fmt(key, row.get(key)), w - 2) for _, key, w, _ in spec]
            h = max(len(c) for c in cells) * line_h + 1.5
            if self.get_y() + h > self.page_break_trigger:
                self.add_page()
                header_row()
            y0, x = self.get_y(), self.l_margin
            for (_, _, w, align), lines in zip(spec, cells):
                if i % 2 == 1:
                    self.set_fill_color(*LIGHT)
                    self.rect(x, y0, w, h, "F")
                self.rect(x, y0, w, h)
                for j, line in enumerate(lines):
                    self.set_xy(x + 1, y0 + 0.75 + j * line_h)
                    self.cell(w - 2, line_h, line, 0, 0, align)
                x += w
            self.set_xy(self.l_margin, y0 + h)
        if len(df) > cap:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(*GREY)
            self.cell(0, 5, f"Showing the first {cap} of {len(df)} records. Download the full list from the app.", 0, 1)
            self.set_text_color(0, 0, 0)


# ---------- the report ----------

def build_report(audit, findings):
    pdf = AuditPDF(audit.get("reference", ""))
    pdf.add_page()

    # title block
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(*NAVY)
    pdf.cell(0, 9, "Payroll Audit Report", 0, 1)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*GREY)
    pdf.cell(0, 5, "HR records compared with Finance payments", 0, 1)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(3)

    # audit details
    details = [
        ("Audit reference", audit.get("reference")),
        ("Date and time", audit.get("created_at")),
        ("HR file", f"{audit.get('hr_file')} ({audit.get('hr_rows')} rows)"),
        ("Finance file", f"{audit.get('finance_file')} ({audit.get('finance_rows')} rows)"),
        ("Filters applied", audit.get("filters")),
        ("Invalid rows excluded", audit.get("invalid_rows")),
    ]
    for label, value in details:
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(42, 5.5, clean(label))
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 5.5, clean(value), 0, 1)

    # risk summary
    pdf.section("Risk Summary")
    score, level = audit.get("risk_score", 0), audit.get("risk_level", "")
    x, y = 10, pdf.get_y()
    pdf.set_fill_color(*LEVEL_COLORS.get(level, (100, 100, 100)))
    pdf.rect(x, y, 60, 34, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 30)
    pdf.set_xy(x, y + 4)
    pdf.cell(60, 14, f"{score}/100", 0, 0, "C")
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_xy(x, y + 19)
    pdf.cell(60, 8, clean(level), 0, 0, "C")
    pdf.set_font("Helvetica", "", 8)
    pdf.set_xy(x, y + 27)
    pdf.cell(60, 5, "Audit risk score", 0, 0, "C")
    pdf.set_text_color(0, 0, 0)

    flagged, audited = audit.get("records_flagged"), audit.get("records_audited")
    payroll, at_risk = audit.get("payroll") or 0, audit.get("money_at_risk") or 0
    facts = [("Money at risk", money(at_risk)),
             ("Total payroll audited", money(payroll)),
             ("Payroll at risk", f"{at_risk / payroll:.1%}" if payroll else "n/a")]
    if flagged is not None and audited:
        facts.append(("Records flagged by checks", f"{flagged} of {audited} ({flagged / audited:.1%})"))
    ml = audit.get("ml_flagged")
    facts.append(("Payments flagged by ML", "not run" if ml is None else str(ml)))
    fy = y + 1
    for label, value in facts:
        pdf.set_xy(78, fy)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(48, 6, clean(label))
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 6, clean(value))
        fy += 6.4
    pdf.set_xy(10, y + 38)

    # findings chart
    pdf.section("Findings by Category")
    rows = [("Missing payments", audit.get("missing")), ("Unknown records", audit.get("unknown")),
            ("Salary mismatches", audit.get("mismatches")), ("Duplicate records", audit.get("duplicates")),
            ("Unusual payments (IQR)", audit.get("anomalies")), ("ML-flagged payments", audit.get("ml_flagged"))]
    top = max([v or 0 for _, v in rows] + [1])
    for label, value in rows:
        y0 = pdf.get_y()
        pdf.set_font("Helvetica", "", 9)
        pdf.set_xy(10, y0)
        pdf.cell(55, 6.5, clean(label))
        pdf.set_fill_color(*NAVY)
        if value:
            pdf.rect(66, y0 + 1, 100 * value / top, 4.5, "F")
        pdf.set_xy(66 + 100 * (value or 0) / top + 2, y0)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(20, 6.5, "n/a" if value is None else str(value))
        pdf.set_xy(10, y0 + 7)

    # money at risk
    pdf.section("Money at Risk")
    for label, value in money_breakdown(findings).items():
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(120, 6, clean(label), "B")
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(40, 6, money(value), "B", 1, "R")
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(120, 7, "Total money at risk")
    pdf.cell(40, 7, money(at_risk), 0, 1, "R")

    # recommendations
    pdf.section("Recommendations")
    pdf.set_font("Helvetica", "", 9)
    for i, text in enumerate(recommendations(audit, findings), 1):
        pdf.set_x(10)
        pdf.multi_cell(0, 5, clean(f"{i}. {text}"))
        pdf.ln(1.5)

    # detailed findings
    for name in SECTION_ORDER:
        df = findings.get(name)
        if df is None or df.empty:
            continue
        if name == "Duplicates":                       # keep each duplicate pair together
            df = df.sort_values(KEYS, kind="stable")
        pdf.section(f"{name} ({len(df)})")
        pdf.table(COLUMN_SPECS[name], df)

    # method notes
    pdf.section("About this report")
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(*GREY)
    notes = [
        "Records are matched on employee ID and pay period. Extra spaces are trimmed; rows with blank, non-numeric or negative amounts are excluded and listed under Data Quality Issues.",
        "The risk score is rule-based: 50% share of records flagged (10% or more counts as the maximum) plus 50% share of payroll money at risk (5% or more counts as the maximum). Under 20 is Low, under 50 is Medium, otherwise High.",
        "Unusual payments come from a statistical IQR check and an Isolation Forest machine-learning model. They are leads for review, not proof of error, and they do not change the risk score.",
        f"ML sensitivity used: {audit.get('ml_sensitivity')}% of payments expected to be unusual.",
        "This report was generated automatically and should be reviewed by a person before action is taken.",
    ]
    for n in notes:
        pdf.set_x(10)
        pdf.multi_cell(0, 4.2, clean("- " + n))
        pdf.ln(1)

    return pdf.output(dest="S").encode("latin-1")
