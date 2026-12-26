"""Interactive charts (Altair, which ships with Streamlit). Hover for details; the scatter also zooms and pans."""
import altair as alt
import pandas as pd

alt.data_transformers.disable_max_rows()

BLUE, RED, GREY = "#4c8bf5", "#e0453a", "#8d97a8"
MAX_POINTS = 5000


def findings_bar(summary):
    """summary: DataFrame with 'Issue Category' and 'Records Detected'."""
    return (
        alt.Chart(summary)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Records Detected:Q", title="Records flagged"),
            y=alt.Y("Issue Category:N", sort="-x", title=None),
            color=alt.Color("Issue Category:N", legend=None),
            tooltip=["Issue Category", "Records Detected"],
        )
        .properties(height=230)
    )


def method_bar(cmp_df):
    """cmp_df: DataFrame with 'Method' and 'Payments flagged'."""
    return (
        alt.Chart(cmp_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Payments flagged:Q", title="Payments flagged"),
            y=alt.Y("Method:N", sort="-x", title=None),
            color=alt.Color("Method:N", legend=None),
            tooltip=["Method", "Payments flagged"],
        )
        .properties(height=160)
    )


def money_bar(breakdown):
    """breakdown: DataFrame with 'Category' and 'Amount'."""
    return (
        alt.Chart(breakdown)
        .mark_bar(cornerRadiusEnd=4, color=BLUE)
        .encode(
            x=alt.X("Amount:Q", title="Money at risk"),
            y=alt.Y("Category:N", sort="-x", title=None),
            tooltip=["Category", alt.Tooltip("Amount:Q", format=",.0f")],
        )
        .properties(height=170)
    )


def risk_trend(audits):
    """audits: DataFrame with reference, created_at, risk_score, risk_level."""
    d = audits[["reference", "created_at", "risk_score", "risk_level"]].copy()
    d["created_at"] = pd.to_datetime(d["created_at"])
    line = (
        alt.Chart(d)
        .mark_line(point=alt.OverlayMarkDef(size=80, color=BLUE), color=BLUE)
        .encode(
            x=alt.X("created_at:T", title="Date saved"),
            y=alt.Y("risk_score:Q", scale=alt.Scale(domain=[0, 100]), title="Risk score"),
            tooltip=[
                alt.Tooltip("reference:N", title="Audit"),
                alt.Tooltip("created_at:T", title="Saved", format="%Y-%m-%d %H:%M"),
                alt.Tooltip("risk_score:Q", title="Risk score"),
                alt.Tooltip("risk_level:N", title="Level"),
            ],
        )
    )
    bands = (
        alt.Chart(pd.DataFrame({"y": [20, 50]}))
        .mark_rule(strokeDash=[4, 4], color=GREY)
        .encode(y=alt.Y("y:Q", scale=alt.Scale(domain=[0, 100]), title="Risk score"))
    )
    return (bands + line).properties(height=260)


def ml_scatter(scored):
    """scored: DataFrame with employee_id, pay_period, expected_salary, paid_amount, ml_score, ml_flag.
    Dots on the dotted diagonal were paid exactly what HR expected."""
    d = scored[["employee_id", "pay_period", "expected_salary", "paid_amount", "ml_score", "ml_flag"]].copy()
    if len(d) > MAX_POINTS:                       # keep every flagged point, sample the rest
        flagged = d[d["ml_flag"]]
        rest = d[~d["ml_flag"]].sample(max(MAX_POINTS - len(flagged), 0), random_state=1)
        d = pd.concat([flagged, rest])
    d["Flagged by ML"] = d["ml_flag"].map({True: "Yes", False: "No"})
    d = d.drop(columns="ml_flag")

    x_title, y_title = "Expected salary (HR)", "Paid amount (Finance)"
    log = alt.Scale(type="log")
    points = (
        alt.Chart(d)
        .mark_circle(size=60)
        .encode(
            x=alt.X("expected_salary:Q", scale=log, title=x_title),
            y=alt.Y("paid_amount:Q", scale=log, title=y_title),
            color=alt.Color("Flagged by ML:N",
                            scale=alt.Scale(domain=["No", "Yes"], range=[GREY, RED])),
            opacity=alt.condition(alt.datum["Flagged by ML"] == "Yes", alt.value(0.95), alt.value(0.35)),
            tooltip=[
                alt.Tooltip("employee_id:N", title="Employee"),
                alt.Tooltip("pay_period:N", title="Period"),
                alt.Tooltip("expected_salary:Q", title="Expected", format=",.0f"),
                alt.Tooltip("paid_amount:Q", title="Paid", format=",.0f"),
                alt.Tooltip("ml_score:Q", title="ML score", format=".3f"),
            ],
        )
    )
    lo = float(min(d["expected_salary"].min(), d["paid_amount"].min()))
    hi = float(max(d["expected_salary"].max(), d["paid_amount"].max()))
    diag = (
        alt.Chart(pd.DataFrame({"x": [lo, hi], "y": [lo, hi]}))
        .mark_line(strokeDash=[5, 5], color="#bbbbbb")
        .encode(x=alt.X("x:Q", scale=log, title=x_title), y=alt.Y("y:Q", scale=log, title=y_title))
    )
    return (diag + points).properties(height=380).interactive()
