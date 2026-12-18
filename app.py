"""
Bank Marketing Performance Analysis — Standalone Streamlit BI Dashboard
=======================================================================
Reuses the verified preprocessing logic, feature engineering, exploratory
methodology, and sensitivity checks from the
DAS7000 portfolio study on the UCI Portuguese Bank Marketing dataset
(Moro, Cortez & Rita, 2014).

Runs locally on Windows without cloud services, API keys, or tunnels.
"""

from __future__ import annotations

import html
import inspect
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Bank Marketing Performance Analysis",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Constants & Domain Ordering (Aligned with Notebook Methodology)
# ---------------------------------------------------------------------------
DATASET_FILENAME = "bank-full-proper-csv.csv"

REQUIRED_COLUMNS: List[str] = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "y",
]

AGE_BINS = [17, 29, 39, 49, 59, np.inf]
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60+"]

BALANCE_BINS = [-np.inf, -1, 0, 1000, 5000, np.inf]
BALANCE_LABELS = ["Negative", "Zero", "Low", "Medium", "High"]

CAMPAIGN_BINS = [0, 1, 3, 6, np.inf]
CAMPAIGN_LABELS = ["1", "2-3", "4-6", "7+"]

MONTH_ORDER = [
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
]

EDUCATION_ORDER = ["primary", "secondary", "tertiary", "unknown"]
MARITAL_ORDER = ["single", "divorced", "married"]
CONTACT_ORDER = ["cellular", "telephone", "unknown"]
POUTCOME_ORDER = ["success", "other", "failure", "unknown"]

# Cohesive Executive Banking BI Palette
COLORS = {
    "navy": "#0F2942",
    "primary": "#1D4ED8",
    "teal": "#0284C7",
    "emerald": "#059669",
    "amber": "#D97706",
    "rose": "#DC2626",
    "slate": "#64748B",
    "light_slate": "#CBD5E1",
    "bg_card": "#FFFFFF",
    "bg_soft": "#F8FAFC",
    "border": "#E2E8F0",
    "text_dark": "#0F172A",
    "text_muted": "#475569",
}

PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

_PLOTLY_SUPPORTS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters
_BUTTON_SUPPORTS_WIDTH = "width" in inspect.signature(st.button).parameters


# ---------------------------------------------------------------------------
# Cross-Version UI Renderers (Charts & Clean Wrapped BI Tables)
# ---------------------------------------------------------------------------
def render_plotly(fig: go.Figure, key: str) -> None:
    """Render a Plotly figure cleanly across Streamlit versions without warnings."""
    if _PLOTLY_SUPPORTS_WIDTH:
        st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG, key=key)
    else:
        st.plotly_chart(
            fig, use_container_width=True, theme=None, config=PLOTLY_CONFIG, key=key
        )


def render_bi_table(
    df: pd.DataFrame,
    right_align_cols: Optional[List[str]] = None,
) -> None:
    """
    Render a clean, full-width, wrap-friendly HTML BI table so no columns or
    analytical narratives are truncated with '...' in dark mode or PDF exports.
    """
    if df.empty:
        st.info("No rows available for the current selection.")
        return

    right_set = set(right_align_cols or [])
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            right_set.add(col)

    ths = "".join(
        f"<th class='{'num-col' if col in right_set else ''}'>{html.escape(str(col))}</th>"
        for col in df.columns
    )

    rows_html = []
    for _, row in df.iterrows():
        tds = []
        for col in df.columns:
            val = row[col]
            if isinstance(val, (int, np.integer)):
                formatted = f"{int(val):,}"
            elif isinstance(val, (float, np.floating)):
                formatted = f"{float(val):,.2f}"
            else:
                formatted = str(val)
            cls = "num-col" if col in right_set else ""
            tds.append(f"<td class='{cls}'>{html.escape(formatted)}</td>")
        rows_html.append(f"<tr>{''.join(tds)}</tr>")

    table_html = f"""
    <div class="bi-table-wrap">
        <table class="bi-table">
            <thead><tr>{ths}</tr></thead>
            <tbody>{''.join(rows_html)}</tbody>
        </table>
    </div>
    """
    st.markdown(table_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Custom CSS Styling (Polished Cards, Clean Chart Framing, Print-Safe Layout)
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            max-width: 1460px;
        }

        /* Header Banner */
        .dashboard-banner {
            background: linear-gradient(135deg, #0F2942 0%, #1B3A5C 58%, #0369A1 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.15rem;
            box-shadow: 0 6px 18px rgba(15, 41, 66, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.12);
        }
        .dashboard-banner h1 {
            color: #FFFFFF !important;
            font-size: 1.8rem !important;
            font-weight: 700 !important;
            margin: 0 0 0.35rem 0 !important;
            letter-spacing: -0.01em;
        }
        .dashboard-banner p {
            color: #E2E8F0 !important;
            font-size: 0.94rem !important;
            margin: 0 !important;
            line-height: 1.45;
        }
        .provenance-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 0.85rem;
        }
        .prov-pill {
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.25);
            color: #F8FAFC;
            padding: 0.24rem 0.72rem;
            border-radius: 999px;
            font-size: 0.79rem;
            font-weight: 500;
        }

        /* KPI Cards */
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-top: 4px solid #0284C7;
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
            min-height: 126px;
            margin-bottom: 0.4rem;
        }
        .kpi-card.accent-navy { border-top-color: #0F2942; }
        .kpi-card.accent-emerald { border-top-color: #059669; }
        .kpi-card.accent-teal { border-top-color: #0284C7; }
        .kpi-card.accent-amber { border-top-color: #D97706; }
        .kpi-label {
            color: #475569;
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            color: #0F172A;
            font-size: 1.8rem;
            font-weight: 700;
            line-height: 1.15;
            margin-bottom: 0.45rem;
        }
        .kpi-sub {
            font-size: 0.79rem;
            font-weight: 500;
            color: #475569;
            display: flex;
            align-items: center;
            gap: 0.35rem;
            flex-wrap: wrap;
        }
        .delta-pos {
            background-color: #DCFCE7;
            color: #166534;
            padding: 0.12rem 0.48rem;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.75rem;
        }
        .delta-neg {
            background-color: #FEE2E2;
            color: #991B1B;
            padding: 0.12rem 0.48rem;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.75rem;
        }
        .delta-neutral {
            background-color: #F1F5F9;
            color: #334155;
            padding: 0.12rem 0.48rem;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.75rem;
        }

        /* Framed Plotly Chart Cards */
        [data-testid="stPlotlyChart"] {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 12px;
            padding: 0.45rem 0.55rem 0.25rem 0.55rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
            margin-bottom: 0.65rem;
            overflow: hidden;
        }

        /* Narrative & Indicator Cards */
        .section-card {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 12px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 0.9rem;
            color: #0F172A;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        }
        .section-card h4 {
            color: #0F2942 !important;
            margin-top: 0 !important;
            margin-bottom: 0.55rem !important;
            font-size: 1.03rem !important;
            font-weight: 700 !important;
        }
        .section-card p, .section-card li {
            color: #334155 !important;
            font-size: 0.90rem !important;
            line-height: 1.58 !important;
            margin-bottom: 0.38rem;
        }
        .section-card ul {
            padding-left: 1.2rem;
            margin-bottom: 0;
        }
        /* Fix dark-theme code blocks inside white cards */
        .section-card code, .bi-code {
            background-color: #EFF6FF !important;
            color: #1E40AF !important;
            border: 1px solid #BFDBFE !important;
            padding: 0.08rem 0.4rem !important;
            border-radius: 5px !important;
            font-size: 0.83rem !important;
            font-weight: 600 !important;
        }

        /* Scope & Governance Callout Banners */
        .scope-banner-full {
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 5px solid #1D4ED8;
            color: #1E3A8A;
            padding: 0.9rem 1.15rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            font-size: 0.9rem;
            line-height: 1.5;
        }
        .scope-banner-filtered {
            background-color: #ECFDF5;
            border: 1px solid #A7F3D0;
            border-left: 5px solid #059669;
            color: #065F46;
            padding: 0.9rem 1.15rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            font-size: 0.9rem;
            line-height: 1.5;
        }
        .caution-banner {
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 5px solid #D97706;
            color: #78350F;
            padding: 0.9rem 1.15rem;
            border-radius: 10px;
            margin-top: 0.4rem;
            margin-bottom: 1rem;
            font-size: 0.89rem;
            line-height: 1.5;
        }
        .filter-status-bar {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E1;
            color: #1E293B;
            padding: 0.65rem 1.1rem;
            border-radius: 10px;
            margin-top: 0.65rem;
            margin-bottom: 1rem;
            font-size: 0.86rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.6rem;
        }

        /* Clean Full-Width Wrapped BI HTML Tables */
        .bi-table-wrap {
            width: 100%;
            overflow-x: auto;
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 12px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
            margin-bottom: 1rem;
        }
        table.bi-table {
            width: 100%;
            border-collapse: collapse;
            font-family: "Segoe UI", Inter, Arial, sans-serif;
            font-size: 0.86rem;
            color: #0F172A;
            background: #FFFFFF;
        }
        table.bi-table thead th {
            background-color: #0F2942;
            color: #FFFFFF;
            font-weight: 600;
            text-align: left;
            padding: 0.72rem 0.9rem;
            border-bottom: 2px solid #0F2942;
            white-space: nowrap;
        }
        table.bi-table thead th.num-col {
            text-align: right;
        }
        table.bi-table tbody td {
            padding: 0.68rem 0.9rem;
            border-bottom: 1px solid #E2E8F0;
            color: #1E293B;
            vertical-align: top;
            line-height: 1.48;
            word-wrap: break-word;
        }
        table.bi-table tbody td.num-col {
            text-align: right;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
            font-weight: 500;
        }
        table.bi-table tbody tr:nth-child(even) {
            background-color: #F8FAFC;
        }
        table.bi-table tbody tr:hover {
            background-color: #EFF6FF;
        }

        /* Sidebar Filter Spacing Cleanup */
        section[data-testid="stSidebar"] .stMultiSelect {
            margin-bottom: 0.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Dataset Resolution & Preprocessing (Notebook-Verified Pipeline)
# ---------------------------------------------------------------------------
def resolve_dataset_path(custom_path: Optional[str] = None) -> Path:
    """
    Resolve the CSV dataset using a relative path from the project directory,
    with safe fallback relative to app.py when launched from a parent folder.
    """
    if custom_path:
        return Path(custom_path)

    env_override = os.environ.get("BANK_MARKETING_CSV_PATH")
    if env_override:
        return Path(env_override)

    rel_cwd = Path(DATASET_FILENAME)
    if rel_cwd.is_file():
        return rel_cwd

    rel_script = Path(__file__).resolve().parent / DATASET_FILENAME
    if rel_script.is_file():
        return rel_script

    return rel_cwd


def preprocess_dataframe(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Validate and preprocess a raw Bank Marketing DataFrame using the exact
    methodology from the DAS7000 Colab notebook:
      - Retain implicit 'unknown' strings and pdays = -1 / previous = 0
      - Retain financial balance outliers for baseline fidelity
      - Map target `y` ('yes'/'no') -> numeric `subscribed` (1/0)
      - Engineer `age_group`, `balance_group`, and `campaign_group` via pd.cut
    """
    if df_raw is None or df_raw.empty:
        raise ValueError("Dataset contains zero records.")

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df_raw.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(missing_cols)}"
        )

    audit_stats = {
        "raw_rows": int(len(df_raw)),
        "raw_cols": int(df_raw.shape[1]),
        "formal_nulls": int(df_raw[REQUIRED_COLUMNS].isna().sum().sum()),
        "duplicate_rows": int(df_raw.duplicated().sum()),
    }

    df_clean = df_raw.copy()

    categorical_cols = [
        "job",
        "marital",
        "education",
        "default",
        "housing",
        "loan",
        "contact",
        "month",
        "poutcome",
    ]
    for col in categorical_cols:
        df_clean[col] = (
            df_clean[col]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .str.lower()
        )

    numeric_cols = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
    for col in numeric_cols:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

    df_clean["y_norm"] = df_clean["y"].astype(str).str.strip().str.lower()
    df_clean["subscribed"] = df_clean["y_norm"].map({"yes": 1, "no": 0})
    df_clean = df_clean.dropna(
        subset=["age", "balance", "campaign", "pdays", "previous", "subscribed"]
    ).copy()
    if df_clean.empty:
        raise ValueError("No valid records remained after numeric/target validation.")

    df_clean["subscribed"] = df_clean["subscribed"].astype(int)
    df_clean.drop(columns=["y_norm"], inplace=True)

    df_clean["age_group"] = pd.cut(
        df_clean["age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
    )

    df_clean["balance_group"] = pd.cut(
        df_clean["balance"],
        bins=BALANCE_BINS,
        labels=BALANCE_LABELS,
    )

    df_clean["campaign_group"] = pd.cut(
        df_clean["campaign"],
        bins=CAMPAIGN_BINS,
        labels=CAMPAIGN_LABELS,
    )

    present_months = [m for m in MONTH_ORDER if m in set(df_clean["month"].unique())]
    extra_months = sorted(set(df_clean["month"].unique()) - set(MONTH_ORDER))
    df_clean["month"] = pd.Categorical(
        df_clean["month"],
        categories=present_months + extra_months,
        ordered=True,
    )

    audit_stats["clean_rows"] = int(len(df_clean))
    audit_stats["clean_cols"] = int(df_clean.shape[1])
    return df_clean, audit_stats


@st.cache_data(show_spinner="Loading and validating Bank Marketing dataset...")
def load_and_preprocess_data(file_path_str: str) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load raw Bank Marketing CSV from a local path and preprocess it."""
    path = Path(file_path_str)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found at '{path}'. Ensure '{DATASET_FILENAME}' "
            "is placed in the project directory alongside app.py."
        )

    if path.stat().st_size == 0:
        raise ValueError(f"Dataset file '{path}' is empty (0 bytes).")

    df_raw = pd.read_csv(path)
    return preprocess_dataframe(df_raw)


# ---------------------------------------------------------------------------
# Safe Metric & Aggregation Calculators
# ---------------------------------------------------------------------------
def compute_kpis(df: pd.DataFrame) -> Dict[str, float]:
    """Safely compute core KPIs with full zero-division protection."""
    total_records = int(len(df))
    if total_records == 0:
        return {
            "total_records": 0,
            "total_subscriptions": 0,
            "non_subscriptions": 0,
            "conversion_rate": 0.0,
            "avg_balance": 0.0,
            "median_balance": 0.0,
            "avg_campaign": 0.0,
            "median_campaign": 0.0,
            "known_contact_pct": 0.0,
            "prior_contacted_pct": 0.0,
            "debt_free_pct": 0.0,
        }

    total_subs = int(df["subscribed"].sum())
    non_subs = total_records - total_subs
    conv_rate = float(df["subscribed"].mean() * 100.0)
    avg_bal = float(df["balance"].mean())
    med_bal = float(df["balance"].median())
    avg_camp = float(df["campaign"].mean())
    med_camp = float(df["campaign"].median())
    known_contact_pct = float((df["contact"] != "unknown").mean() * 100.0)
    prior_contacted_pct = float((df["pdays"] != -1).mean() * 100.0)
    debt_free_pct = float(
        ((df["housing"] == "no") & (df["loan"] == "no") & (df["default"] == "no")).mean()
        * 100.0
    )

    return {
        "total_records": total_records,
        "total_subscriptions": total_subs,
        "non_subscriptions": non_subs,
        "conversion_rate": conv_rate,
        "avg_balance": avg_bal,
        "median_balance": med_bal,
        "avg_campaign": avg_camp,
        "median_campaign": med_camp,
        "known_contact_pct": known_contact_pct,
        "prior_contacted_pct": prior_contacted_pct,
        "debt_free_pct": debt_free_pct,
    }


def aggregate_dimension(
    df: pd.DataFrame,
    col: str,
    category_order: Optional[List[str]] = None,
    sort_by_rate: bool = False,
) -> pd.DataFrame:
    """
    Aggregate records, subscriptions, conversion rate (%), sample share (%),
    and mean balance (€) for a categorical dimension safely.
    """
    total_n = len(df)
    if total_n == 0:
        return pd.DataFrame(
            columns=[
                col,
                "records",
                "subscriptions",
                "non_subscriptions",
                "conversion_pct",
                "share_pct",
                "avg_balance",
            ]
        )

    grouped = (
        df.groupby(col, observed=False)
        .agg(
            records=("subscribed", "count"),
            subscriptions=("subscribed", "sum"),
            avg_balance=("balance", "mean"),
        )
        .reset_index()
    )

    if category_order is not None:
        grouped[col] = pd.Categorical(
            grouped[col].astype(str), categories=category_order, ordered=True
        )
        grouped = grouped.sort_values(col).reset_index(drop=True)
    else:
        grouped[col] = grouped[col].astype(str)

    grouped = grouped[grouped["records"] > 0].copy()
    if grouped.empty:
        return pd.DataFrame(
            columns=[
                col,
                "records",
                "subscriptions",
                "non_subscriptions",
                "conversion_pct",
                "share_pct",
                "avg_balance",
            ]
        )

    grouped["non_subscriptions"] = grouped["records"] - grouped["subscriptions"]
    grouped["conversion_pct"] = np.where(
        grouped["records"] > 0,
        (grouped["subscriptions"] / grouped["records"]) * 100.0,
        0.0,
    )
    grouped["share_pct"] = (grouped["records"] / total_n) * 100.0
    grouped["avg_balance"] = grouped["avg_balance"].fillna(0.0)

    if sort_by_rate:
        grouped = grouped.sort_values(
            by=["conversion_pct", "records"], ascending=[True, True]
        ).reset_index(drop=True)

    return grouped


def compute_sensitivity_metrics(df_scope: pd.DataFrame) -> Dict[str, object]:
    """
    Compute notebook sensitivity checks (unknown contact exclusion & Tukey 1.5xIQR
    balance outlier analysis) dynamically on the given dataframe scope.
    """
    n_total = len(df_scope)
    if n_total == 0:
        return {"empty": True}

    baseline_subs = int(df_scope["subscribed"].sum())
    baseline_rate = float(df_scope["subscribed"].mean() * 100.0)
    baseline_mean_bal = float(df_scope["balance"].mean())
    baseline_med_bal = float(df_scope["balance"].median())

    # 1. Known contact channel subset (excluding contact == 'unknown')
    known_df = df_scope[df_scope["contact"] != "unknown"]
    unknown_df = df_scope[df_scope["contact"] == "unknown"]
    known_n = int(len(known_df))
    unknown_n = int(len(unknown_df))
    known_subs = int(known_df["subscribed"].sum()) if known_n > 0 else 0
    unknown_subs = int(unknown_df["subscribed"].sum()) if unknown_n > 0 else 0
    known_rate = float(known_df["subscribed"].mean() * 100.0) if known_n > 0 else 0.0
    unknown_rate = (
        float(unknown_df["subscribed"].mean() * 100.0) if unknown_n > 0 else 0.0
    )
    known_mean_bal = float(known_df["balance"].mean()) if known_n > 0 else 0.0
    known_med_bal = float(known_df["balance"].median()) if known_n > 0 else 0.0

    # 2. Tukey 1.5 x IQR Balance Outlier Analysis
    q1 = float(df_scope["balance"].quantile(0.25))
    q3 = float(df_scope["balance"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    inlier_mask = df_scope["balance"].between(lower_fence, upper_fence)
    inliers_df = df_scope[inlier_mask]
    outliers_df = df_scope[~inlier_mask]

    inliers_n = int(len(inliers_df))
    outliers_n = int(len(outliers_df))
    inliers_subs = int(inliers_df["subscribed"].sum()) if inliers_n > 0 else 0
    outliers_subs = int(outliers_df["subscribed"].sum()) if outliers_n > 0 else 0
    inliers_rate = (
        float(inliers_df["subscribed"].mean() * 100.0) if inliers_n > 0 else 0.0
    )
    outliers_rate = (
        float(outliers_df["subscribed"].mean() * 100.0) if outliers_n > 0 else 0.0
    )
    inliers_mean_bal = float(inliers_df["balance"].mean()) if inliers_n > 0 else 0.0
    inliers_med_bal = float(inliers_df["balance"].median()) if inliers_n > 0 else 0.0
    outliers_mean_bal = float(outliers_df["balance"].mean()) if outliers_n > 0 else 0.0
    outliers_med_bal = float(outliers_df["balance"].median()) if outliers_n > 0 else 0.0

    # 3. Prior Contacted Subset (excluding pdays == -1)
    prior_df = df_scope[df_scope["pdays"] != -1]
    uncontacted_df = df_scope[df_scope["pdays"] == -1]
    prior_n = int(len(prior_df))
    uncontacted_n = int(len(uncontacted_df))
    prior_subs = int(prior_df["subscribed"].sum()) if prior_n > 0 else 0
    prior_rate = float(prior_df["subscribed"].mean() * 100.0) if prior_n > 0 else 0.0
    uncontacted_rate = (
        float(uncontacted_df["subscribed"].mean() * 100.0)
        if uncontacted_n > 0
        else 0.0
    )
    prior_mean_bal = float(prior_df["balance"].mean()) if prior_n > 0 else 0.0
    prior_med_bal = float(prior_df["balance"].median()) if prior_n > 0 else 0.0

    comparison_table = pd.DataFrame(
        [
            {
                "Processing Assumption": "1. Baseline (Full Retained Sample)",
                "Records (n)": n_total,
                "Share (%)": round(100.0, 2),
                "Subscriptions": baseline_subs,
                "Conversion (%)": round(baseline_rate, 2),
                "Delta vs Base (pp)": round(0.00, 2),
                "Mean Balance (€)": round(baseline_mean_bal, 2),
                "Median Balance (€)": round(baseline_med_bal, 2),
                "Methodological Decision": "Adopted as primary baseline to preserve full operational population.",
            },
            {
                "Processing Assumption": "2. Exclude Unknown Contact (contact != 'unknown')",
                "Records (n)": known_n,
                "Share (%)": round((known_n / n_total) * 100.0, 2),
                "Subscriptions": known_subs,
                "Conversion (%)": round(known_rate, 2),
                "Delta vs Base (pp)": round(known_rate - baseline_rate, 2),
                "Mean Balance (€)": round(known_mean_bal, 2),
                "Median Balance (€)": round(known_med_bal, 2),
                "Methodological Decision": "Rejected listwise deletion; dropping unknown contacts inflates headline rate.",
            },
            {
                "Processing Assumption": "3. Balance IQR Inliers Only (Within 1.5×IQR)",
                "Records (n)": inliers_n,
                "Share (%)": round((inliers_n / n_total) * 100.0, 2),
                "Subscriptions": inliers_subs,
                "Conversion (%)": round(inliers_rate, 2),
                "Delta vs Base (pp)": round(inliers_rate - baseline_rate, 2),
                "Mean Balance (€)": round(inliers_mean_bal, 2),
                "Median Balance (€)": round(inliers_med_bal, 2),
                "Methodological Decision": "Rejected outlier removal; strips high-liquidity clients and depresses conversion.",
            },
            {
                "Processing Assumption": "4. Balance IQR Outliers Only (Outside 1.5×IQR)",
                "Records (n)": outliers_n,
                "Share (%)": round((outliers_n / n_total) * 100.0, 2),
                "Subscriptions": outliers_subs,
                "Conversion (%)": round(outliers_rate, 2),
                "Delta vs Base (pp)": round(outliers_rate - baseline_rate, 2),
                "Mean Balance (€)": round(outliers_mean_bal, 2),
                "Median Balance (€)": round(outliers_med_bal, 2),
                "Methodological Decision": "Retained via ordinal balance_group tiers; high-balance clients convert strongly.",
            },
            {
                "Processing Assumption": "5. Previously Contacted Only (Exclude pdays = -1)",
                "Records (n)": prior_n,
                "Share (%)": round((prior_n / n_total) * 100.0, 2),
                "Subscriptions": prior_subs,
                "Conversion (%)": round(prior_rate, 2),
                "Delta vs Base (pp)": round(prior_rate - baseline_rate, 2),
                "Mean Balance (€)": round(prior_mean_bal, 2),
                "Median Balance (€)": round(prior_med_bal, 2),
                "Methodological Decision": "Rejected dropping pdays=-1; preserves first-time outreach majority baseline.",
            },
        ]
    )

    return {
        "empty": False,
        "n_total": n_total,
        "baseline_subs": baseline_subs,
        "baseline_rate": baseline_rate,
        "baseline_mean_bal": baseline_mean_bal,
        "baseline_med_bal": baseline_med_bal,
        "known_n": known_n,
        "unknown_n": unknown_n,
        "known_subs": known_subs,
        "unknown_subs": unknown_subs,
        "known_rate": known_rate,
        "unknown_rate": unknown_rate,
        "known_delta_pp": known_rate - baseline_rate,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "inliers_n": inliers_n,
        "outliers_n": outliers_n,
        "inliers_subs": inliers_subs,
        "outliers_subs": outliers_subs,
        "inliers_rate": inliers_rate,
        "outliers_rate": outliers_rate,
        "inliers_mean_bal": inliers_mean_bal,
        "outliers_mean_bal": outliers_mean_bal,
        "prior_n": prior_n,
        "uncontacted_n": uncontacted_n,
        "prior_rate": prior_rate,
        "uncontacted_rate": uncontacted_rate,
        "comparison_table": comparison_table,
    }


# ---------------------------------------------------------------------------
# Plotly Chart Builders (Zero-Collision Geometry: Dedicated Top Title & Bottom Legend)
# ---------------------------------------------------------------------------
def apply_clean_chart_layout(
    fig: go.Figure,
    title: str,
    subtitle: str = "",
    height: int = 430,
    x_title: str = "",
    y_title: str = "",
    show_legend: bool = True,
    legend_position: str = "top",
    top_margin: int = 110,
    bottom_margin: int = 64,
    left_margin: int = 58,
    right_margin: int = 32,
) -> go.Figure:
    """
    Standardize chart typography and reserve strictly non-overlapping vertical lanes:
      - Title + Subtitle at top of container (16px–54px from top)
      - Dedicated legend strip below subtitle (72px–98px from top when top_margin=110)
        OR at bottom for pie/donut charts that have no x-axis
      - Plot canvas below top_margin
      - Category ticks + x-axis title alone at bottom (zero legend collision!)
    """
    full_title = (
        f"<b>{title}</b>"
        f"<br><span style='font-size:12px;color:#64748B;font-weight:400'>{subtitle}</span>"
        if subtitle
        else f"<b>{title}</b>"
    )

    if legend_position == "bottom":
        legend_cfg = dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0)",
            font=dict(size=11.5, color="#1E293B"),
        )
        effective_top = 76
    else:
        legend_cfg = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0)",
            font=dict(size=11, color="#334155"),
        )
        effective_top = top_margin if show_legend else 76

    fig.update_layout(
        template="plotly_white",
        title=dict(
            text=full_title,
            x=0.015,
            y=0.96,
            xanchor="left",
            yanchor="top",
            font=dict(size=15, color="#0F172A"),
        ),
        height=height,
        margin=dict(
            l=left_margin,
            r=right_margin,
            t=effective_top,
            b=bottom_margin,
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, Arial, sans-serif", size=12, color="#1E293B"),
        showlegend=show_legend,
        legend=legend_cfg,
        hoverlabel=dict(
            bgcolor="#0F2942",
            bordercolor="#0F2942",
            font_size=12,
            font_family="Segoe UI, Inter, Arial, sans-serif",
            font_color="#FFFFFF",
        ),
    )

    fig.update_xaxes(
        title_text=x_title if x_title else None,
        title_font=dict(size=12, color="#334155"),
        title_standoff=10,
        tickfont=dict(size=11, color="#1E293B"),
        showgrid=False,
        linecolor="#CBD5E1",
        automargin=True,
    )
    fig.update_yaxes(
        title_text=y_title if y_title else None,
        title_font=dict(size=12, color="#334155"),
        title_standoff=10,
        tickfont=dict(size=11, color="#1E293B"),
        gridcolor="#F1F5F9",
        zerolinecolor="#CBD5E1",
        automargin=True,
    )
    return fig


def format_compact_count(n: int) -> str:
    """Format sample counts compactly for clean axis labels."""
    if n >= 10000:
        return f"n={n / 1000:.1f}k"
    return f"n={n:,}"


def build_conversion_bar_chart(
    agg_df: pd.DataFrame,
    category_col: str,
    title: str,
    subtitle: str,
    axis_label: str,
    benchmark_rate: float,
    benchmark_label: str = "Portfolio Baseline",
    horizontal: bool = False,
    height: int = 430,
) -> go.Figure:
    """
    Build a collision-free conversion rate bar chart:
      - Sample denominators `(n=...)` are embedded cleanly on category axis ticks
      - Bar tops display ONLY crisp conversion percentages (`17.6%`)
      - Dashed benchmark line renders on `layer='below'` (behind bars/labels) and
        is identified cleanly in the bottom legend instead of overlapping bar text.
    """
    fig = go.Figure()

    above_mask = agg_df["conversion_pct"] >= benchmark_rate
    bar_colors = [
        COLORS["emerald"] if is_above else COLORS["teal"] for is_above in above_mask
    ]

    pct_labels = [f"{v:.2f}%" for v in agg_df["conversion_pct"]]
    raw_cats = [str(c) for c in agg_df[category_col]]

    customdata = np.stack(
        [
            agg_df["records"].astype(int),
            agg_df["subscriptions"].astype(int),
            agg_df["non_subscriptions"].astype(int),
            agg_df["share_pct"],
            agg_df["avg_balance"],
            np.array(raw_cats, dtype=object),
        ],
        axis=-1,
    )

    max_rate = max(float(agg_df["conversion_pct"].max()), benchmark_rate, 5.0)

    if horizontal:
        # Clean right-aligned y-axis tick labels with sample count included
        display_cats = [
            f"{str(cat).capitalize() if str(cat) != 'admin.' else 'Admin.'}  ({format_compact_count(int(rec))})"
            for cat, rec in zip(raw_cats, agg_df["records"])
        ]

        fig.add_trace(
            go.Bar(
                x=agg_df["conversion_pct"],
                y=display_cats,
                orientation="h",
                marker=dict(color=bar_colors, cornerradius=4),
                text=pct_labels,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11, color="#0F172A"),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[5]}</b><br>"
                    "Conversion Rate: <b>%{x:.2f}%</b><br>"
                    "Subscriptions (yes): <b>%{customdata[1]:,}</b><br>"
                    "Non-Subscriptions (no): <b>%{customdata[2]:,}</b><br>"
                    "Segment Denominator (n): <b>%{customdata[0]:,}</b> (%{customdata[3]:.1f}% of view)<br>"
                    "Average Account Balance: <b>€%{customdata[4]:,.2f}</b>"
                    "<extra></extra>"
                ),
                name="Segment Conversion (%)",
                showlegend=False,
            )
        )

        # Subtle benchmark line drawn BELOW bars & text so it never strikes through numbers
        fig.add_vline(
            x=benchmark_rate,
            line_dash="dash",
            line_color=COLORS["amber"],
            line_width=1.8,
            layer="below",
        )

        # Legend entries explaining bar colors and dashed benchmark line cleanly at bottom
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=COLORS["emerald"], symbol="square"),
                name=f"≥ Benchmark ({benchmark_rate:.2f}%)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=COLORS["teal"], symbol="square"),
                name=f"< Benchmark ({benchmark_rate:.2f}%)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color=COLORS["amber"], width=2, dash="dash"),
                name=f"{benchmark_label}: {benchmark_rate:.2f}%",
            )
        )

        apply_clean_chart_layout(
            fig,
            title=title,
            subtitle=subtitle,
            height=height,
            x_title="Conversion Rate (%)",
            y_title="",
            show_legend=True,
            top_margin=112,
            bottom_margin=56,
            left_margin=150,
            right_margin=54,
        )
        fig.update_xaxes(range=[0, max_rate * 1.24], showgrid=True, gridcolor="#F1F5F9")
        fig.update_yaxes(showgrid=False)

    else:
        # Clean 2-line x-axis labels: Category name + compact sample size underneath
        display_cats = [
            f"<b>{str(cat).capitalize() if not str(cat)[0].isdigit() else str(cat)}</b>"
            f"<br><span style='font-size:10.5px;color:#64748B'>({format_compact_count(int(rec))})</span>"
            for cat, rec in zip(raw_cats, agg_df["records"])
        ]

        fig.add_trace(
            go.Bar(
                x=display_cats,
                y=agg_df["conversion_pct"],
                marker=dict(color=bar_colors, cornerradius=5),
                text=pct_labels,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11.5, color="#0F172A"),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[5]}</b><br>"
                    "Conversion Rate: <b>%{y:.2f}%</b><br>"
                    "Subscriptions (yes): <b>%{customdata[1]:,}</b><br>"
                    "Non-Subscriptions (no): <b>%{customdata[2]:,}</b><br>"
                    "Segment Denominator (n): <b>%{customdata[0]:,}</b> (%{customdata[3]:.1f}% of view)<br>"
                    "Average Account Balance: <b>€%{customdata[4]:,.2f}</b>"
                    "<extra></extra>"
                ),
                name="Segment Conversion (%)",
                showlegend=False,
            )
        )

        fig.add_hline(
            y=benchmark_rate,
            line_dash="dash",
            line_color=COLORS["amber"],
            line_width=1.8,
            layer="below",
        )

        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=COLORS["emerald"], symbol="square"),
                name="≥ Benchmark",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=COLORS["teal"], symbol="square"),
                name="< Benchmark",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color=COLORS["amber"], width=2, dash="dash"),
                name=f"{benchmark_label} ({benchmark_rate:.2f}%)",
            )
        )

        apply_clean_chart_layout(
            fig,
            title=title,
            subtitle=subtitle,
            height=height,
            x_title=axis_label,
            y_title="Conversion Rate (%)",
            show_legend=True,
            top_margin=112,
            bottom_margin=68,
        )
        fig.update_yaxes(range=[0, max_rate * 1.24])

    return fig


def build_monthly_dual_axis_chart(
    month_df: pd.DataFrame, benchmark_rate: float, total_n: int
) -> go.Figure:
    """
    Build a clean dual-axis monthly trend chart combining Contact Volume (bars)
    and Conversion Rate % (line) with bottom legend and zero text overlaps.
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    months_cap = [str(m).capitalize() for m in month_df["month"]]
    customdata = np.stack(
        [
            month_df["records"].astype(int),
            month_df["subscriptions"].astype(int),
            month_df["share_pct"],
            month_df["avg_balance"],
        ],
        axis=-1,
    )

    fig.add_trace(
        go.Bar(
            x=months_cap,
            y=month_df["records"],
            name="Contact Volume (n, right axis)",
            marker_color="rgba(148, 163, 184, 0.35)",
            marker_line_color="#94A3B8",
            marker_line_width=1,
            customdata=customdata,
            hovertemplate=(
                "<b>Month: %{x}</b><br>"
                "Customer Contacts (n): <b>%{y:,}</b> (%{customdata[2]:.1f}% of view)<br>"
                "Subscriptions: <b>%{customdata[1]:,}</b><br>"
                "Average Balance: <b>€%{customdata[3]:,.2f}</b>"
                "<extra></extra>"
            ),
        ),
        secondary_y=True,
    )

    rates_list = list(month_df["conversion_pct"])
    point_positions = []
    for idx, val in enumerate(rates_list):
        left_val = rates_list[idx - 1] if idx > 0 else val
        right_val = rates_list[idx + 1] if idx < len(rates_list) - 1 else val
        if val < left_val and val < right_val and val >= 5.0:
            point_positions.append("bottom center")
        else:
            point_positions.append("top center")

    fig.add_trace(
        go.Scatter(
            x=months_cap,
            y=month_df["conversion_pct"],
            name="Conversion Rate (%, left axis)",
            mode="lines+markers+text",
            line=dict(color=COLORS["navy"], width=2.6),
            marker=dict(
                size=8,
                color=COLORS["emerald"],
                line=dict(width=1.5, color=COLORS["navy"]),
            ),
            text=[f"{v:.1f}%" for v in rates_list],
            textposition=point_positions,
            cliponaxis=False,
            textfont=dict(size=10.5, color="#0F172A"),
            customdata=customdata,
            hovertemplate=(
                "<b>Month: %{x}</b><br>"
                "Conversion Rate: <b>%{y:.2f}%</b><br>"
                "Subscriptions: <b>%{customdata[1]:,}</b> / <b>%{customdata[0]:,}</b> contacts"
                "<extra></extra>"
            ),
        ),
        secondary_y=False,
    )

    # Benchmark line rendered behind series and registered in bottom legend
    fig.add_hline(
        y=benchmark_rate,
        line_dash="dash",
        line_color=COLORS["amber"],
        line_width=1.8,
        layer="below",
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line=dict(color=COLORS["amber"], width=2, dash="dash"),
            name=f"Benchmark ({benchmark_rate:.2f}%)",
        ),
        secondary_y=False,
    )

    max_rate = max(float(month_df["conversion_pct"].max()), benchmark_rate, 10.0)
    max_vol = max(int(month_df["records"].max()), 10)

    apply_clean_chart_layout(
        fig,
        title="Monthly Conversion Rate vs. Outreach Volume",
        subtitle=f"Dual-axis view pairs conversion rate (%) with monthly contact count (n = {total_n:,})",
        height=445,
        x_title="Campaign Contact Month",
        y_title="Conversion Rate (%)",
        show_legend=True,
        top_margin=112,
        bottom_margin=58,
        left_margin=60,
        right_margin=64,
    )
    fig.update_yaxes(
        title_text="Conversion Rate (%)",
        range=[0, max_rate * 1.24],
        secondary_y=False,
        gridcolor="#F1F5F9",
        automargin=True,
    )
    fig.update_yaxes(
        title_text="Contact Volume (n)",
        range=[0, max_vol * 1.32],
        secondary_y=True,
        showgrid=False,
        automargin=True,
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar Filter State & Clean Tag-Free Default UX
# ---------------------------------------------------------------------------
FILTER_CONFIG = [
    ("flt_age_group", "Age Group", "age_group"),
    ("flt_job", "Occupation", "job"),
    ("flt_marital", "Marital Status", "marital"),
    ("flt_education", "Education", "education"),
    ("flt_month", "Month", "month"),
    ("flt_contact", "Contact Method", "contact"),
    ("flt_campaign_group", "Campaign Frequency (Contacts)", "campaign_group"),
    ("flt_poutcome", "Previous Campaign Outcome", "poutcome"),
]


def get_ordered_options(df: pd.DataFrame, col: str) -> List[str]:
    """Return clean, domain-ordered unique options for a filter column."""
    present = set(df[col].dropna().astype(str).unique())
    if col == "age_group":
        return [x for x in AGE_LABELS if x in present]
    if col == "month":
        ordered = [m for m in MONTH_ORDER if m in present]
        return ordered + sorted(present - set(ordered))
    if col == "education":
        ordered = [e for e in EDUCATION_ORDER if e in present]
        return ordered + sorted(present - set(ordered))
    if col == "marital":
        ordered = [m for m in MARITAL_ORDER if m in present]
        return ordered + sorted(present - set(ordered))
    if col == "contact":
        ordered = [c for c in CONTACT_ORDER if c in present]
        return ordered + sorted(present - set(ordered))
    if col == "campaign_group":
        return [c for c in CAMPAIGN_LABELS if c in present]
    if col == "poutcome":
        ordered = [p for p in POUTCOME_ORDER if p in present]
        return ordered + sorted(present - set(ordered))
    return sorted(present)


def initialize_filter_state() -> None:
    """
    Initialize sidebar filter selections as empty lists `[]` (meaning 'All included').
    This keeps the sidebar ultra-clean without 45 red tags cluttering or overlapping labels!
    """
    for state_key, _, _ in FILTER_CONFIG:
        if state_key not in st.session_state:
            st.session_state[state_key] = []


def reset_all_filters_callback() -> None:
    """Clear all active filter selections to restore the full 45,211-record baseline."""
    for state_key, _, _ in FILTER_CONFIG:
        st.session_state[state_key] = []


def render_sidebar(
    df_full: pd.DataFrame, options_map: Dict[str, List[str]]
) -> Tuple[pd.DataFrame, bool, List[str], str]:
    """
    Render clean, uncluttered sidebar filters where empty = All categories included,
    and selecting one or more options filters to those specific categories.
    """
    initialize_filter_state()

    with st.sidebar:
        st.markdown("### 🎛️ Analytical Filters")
        st.caption(
            "Select specific categories below to slice the portfolio. "
            "Leave any filter blank to include **All** categories."
        )

        btn_kwargs = {
            "label": "🔄 Reset All Filters",
            "type": "primary",
            "on_click": reset_all_filters_callback,
            "help": "Clear all active filters and restore the 45,211-record baseline.",
        }
        if _BUTTON_SUPPORTS_WIDTH:
            st.button(width="stretch", **btn_kwargs)
        else:
            st.button(use_container_width=True, **btn_kwargs)

        layout_mode = st.radio(
            "Dashboard View Mode",
            options=["Tabbed Sections", "Single-Page Full Report"],
            index=0,
            help="Tabbed Sections keeps each analytical area focused; Single-Page displays all sections sequentially.",
        )

        st.divider()
        st.markdown("##### 👤 Customer Demographics")

        selected_age = st.multiselect(
            "Age Group",
            options=options_map["age_group"],
            placeholder="All age groups",
            key="flt_age_group",
        )
        selected_job = st.multiselect(
            "Occupation",
            options=options_map["job"],
            placeholder="All occupations",
            key="flt_job",
        )
        selected_marital = st.multiselect(
            "Marital Status",
            options=options_map["marital"],
            placeholder="All marital statuses",
            key="flt_marital",
        )
        selected_education = st.multiselect(
            "Education",
            options=options_map["education"],
            placeholder="All education levels",
            key="flt_education",
        )

        st.divider()
        st.markdown("##### 📞 Campaign Execution")

        selected_month = st.multiselect(
            "Month",
            options=options_map["month"],
            format_func=lambda m: m.capitalize(),
            placeholder="All months (Jan–Dec)",
            key="flt_month",
        )
        selected_contact = st.multiselect(
            "Contact Method",
            options=options_map["contact"],
            placeholder="All contact methods",
            key="flt_contact",
        )
        selected_campaign = st.multiselect(
            "Campaign Frequency (Contacts)",
            options=options_map["campaign_group"],
            placeholder="All contact frequencies",
            key="flt_campaign_group",
        )
        selected_poutcome = st.multiselect(
            "Previous Campaign Outcome",
            options=options_map["poutcome"],
            placeholder="All prior outcomes",
            key="flt_poutcome",
        )

    selections = {
        "age_group": (selected_age, "Age Group"),
        "job": (selected_job, "Occupation"),
        "marital": (selected_marital, "Marital Status"),
        "education": (selected_education, "Education"),
        "month": (selected_month, "Month"),
        "contact": (selected_contact, "Contact Method"),
        "campaign_group": (selected_campaign, "Campaign Frequency"),
        "poutcome": (selected_poutcome, "Previous Campaign Outcome"),
    }

    active_filter_summaries: List[str] = []
    mask = pd.Series(True, index=df_full.index)

    for col, (sel_vals, label) in selections.items():
        full_opts = options_map[col]
        # Only filter when a subset of options is selected (empty or all = unfiltered)
        if 0 < len(sel_vals) < len(full_opts):
            active_filter_summaries.append(f"{label} ({len(sel_vals)})")
            mask &= df_full[col].astype(str).isin(sel_vals)

    is_filtered = len(active_filter_summaries) > 0
    filtered_df = df_full[mask].copy()

    with st.sidebar:
        st.divider()
        st.markdown("##### 📊 Active Sample Scope")
        pct_retained = (
            (len(filtered_df) / len(df_full) * 100.0) if len(df_full) > 0 else 0.0
        )
        st.progress(min(max(pct_retained / 100.0, 0.0), 1.0))
        st.caption(
            f"**{len(filtered_df):,}** of **{len(df_full):,}** records active "
            f"(**{pct_retained:.1f}%**)"
        )

    return filtered_df, is_filtered, active_filter_summaries, layout_mode


# ---------------------------------------------------------------------------
# KPI Cards Renderer
# ---------------------------------------------------------------------------
def render_kpi_cards(
    filtered_kpis: Dict[str, float],
    baseline_kpis: Dict[str, float],
    is_filtered: bool,
) -> None:
    c1, c2, c3, c4 = st.columns(4, gap="medium")

    total_rec = int(filtered_kpis["total_records"])
    base_rec = int(baseline_kpis["total_records"])
    rec_share = (total_rec / base_rec * 100.0) if base_rec > 0 else 0.0

    total_subs = int(filtered_kpis["total_subscriptions"])
    base_subs = int(baseline_kpis["total_subscriptions"])
    subs_share = (total_subs / base_subs * 100.0) if base_subs > 0 else 0.0

    conv_rate = filtered_kpis["conversion_rate"]
    base_conv = baseline_kpis["conversion_rate"]
    conv_delta = conv_rate - base_conv

    avg_bal = filtered_kpis["avg_balance"]
    med_bal = filtered_kpis["median_balance"]
    base_bal = baseline_kpis["avg_balance"]
    bal_delta = avg_bal - base_bal

    with c1:
        sub_html = (
            f"<span class='delta-neutral'>{rec_share:.1f}% of {base_rec:,} baseline</span>"
            if is_filtered
            else "<span class='delta-neutral'>100.0% Unfiltered Portfolio</span>"
        )
        st.markdown(
            f"""
            <div class="kpi-card accent-navy">
                <div class="kpi-label">Total Customer Records</div>
                <div class="kpi-value">{total_rec:,}</div>
                <div class="kpi-sub">{sub_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        sub_html = (
            f"<span class='delta-neutral'>{subs_share:.1f}% of {base_subs:,} total yes</span>"
            f"<span>• {int(filtered_kpis['non_subscriptions']):,} no</span>"
            if is_filtered
            else f"<span class='delta-neutral'>{int(filtered_kpis['non_subscriptions']):,} non-subscribed (88.30%)</span>"
        )
        st.markdown(
            f"""
            <div class="kpi-card accent-teal">
                <div class="kpi-label">Total Subscriptions</div>
                <div class="kpi-value">{total_subs:,}</div>
                <div class="kpi-sub">{sub_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        if not is_filtered or total_rec == 0:
            delta_badge = (
                f"<span class='delta-neutral'>Baseline Benchmark: {base_conv:.2f}%</span>"
            )
        else:
            cls = "delta-pos" if conv_delta >= 0 else "delta-neg"
            sign = "+" if conv_delta >= 0 else ""
            delta_badge = (
                f"<span class='{cls}'>{sign}{conv_delta:.2f} pp vs {base_conv:.2f}% baseline</span>"
            )
        st.markdown(
            f"""
            <div class="kpi-card accent-emerald">
                <div class="kpi-label">Conversion Rate (%)</div>
                <div class="kpi-value">{conv_rate:.2f}%</div>
                <div class="kpi-sub">{delta_badge}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c4:
        if not is_filtered or total_rec == 0:
            bal_sub = f"<span class='delta-neutral'>Median: €{med_bal:,.2f} (right-skewed)</span>"
        else:
            cls = "delta-pos" if bal_delta >= 0 else "delta-neg"
            sign = "+" if bal_delta >= 0 else "-"
            bal_sub = (
                f"<span class='{cls}'>{sign}€{abs(bal_delta):,.2f} vs baseline</span>"
                f"<span>• Median: €{med_bal:,.2f}</span>"
            )
        st.markdown(
            f"""
            <div class="kpi-card accent-amber">
                <div class="kpi-label">Average Account Balance (€)</div>
                <div class="kpi-value">€{avg_bal:,.2f}</div>
                <div class="kpi-sub">{bal_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Section 1: Executive Overview
# ---------------------------------------------------------------------------
def render_executive_overview(
    df_view: pd.DataFrame,
    view_kpis: Dict[str, float],
    is_filtered: bool,
) -> None:
    st.markdown("### 📌 Executive Overview")
    st.caption(
        "High-level term-deposit subscription distribution, financial tier conversion performance, "
        "and core operational indicators for the active selection."
    )

    if len(df_view) == 0:
        st.info("No records match the current filter combination. Click 'Reset All Filters' in the sidebar.")
        return

    col_left, col_right = st.columns([1.0, 1.35], gap="medium")

    # 1. Clean Donut Chart (Inside slice % + Center Metric + Bottom Legend -> Zero Title Collisions)
    with col_left:
        subs_count = int(view_kpis["total_subscriptions"])
        nosubs_count = int(view_kpis["non_subscriptions"])
        total_count = int(view_kpis["total_records"])

        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=[
                        f"Subscribed (yes: {subs_count:,})",
                        f"Non-Subscribed (no: {nosubs_count:,})",
                    ],
                    values=[subs_count, nosubs_count],
                    hole=0.60,
                    domain=dict(x=[0.05, 0.95], y=[0.06, 0.92]),
                    marker=dict(
                        colors=[COLORS["emerald"], "#CBD5E1"],
                        line=dict(color="#FFFFFF", width=2.5),
                    ),
                    textinfo="percent",
                    textposition="inside",
                    insidetextorientation="horizontal",
                    textfont=dict(size=12.5, color=["#FFFFFF", "#1E293B"]),
                    hovertemplate=(
                        "<b>%{label}</b><br>"
                        "Customer Records: <b>%{value:,}</b><br>"
                        "Share of Active Sample: <b>%{percent}</b>"
                        "<extra></extra>"
                    ),
                )
            ]
        )
        fig_donut.add_annotation(
            text=(
                f"<b>{view_kpis['conversion_rate']:.2f}%</b>"
                f"<br><span style='font-size:11.5px;color:#475569'>Conversion Rate</span>"
                f"<br><span style='font-size:10.5px;color:#64748B'>n = {total_count:,}</span>"
            ),
            x=0.5,
            y=0.49,
            showarrow=False,
            font=dict(size=18, color="#0F2942"),
        )
        apply_clean_chart_layout(
            fig_donut,
            title="Term-Deposit Subscription Distribution",
            subtitle=f"Target class balance across active records (n = {total_count:,})",
            height=435,
            show_legend=True,
            legend_position="bottom",
            bottom_margin=64,
        )
        render_plotly(fig_donut, key="exec_donut")

    # 2. Overall Conversion Performance Across Financial Balance Tiers
    with col_right:
        bal_agg = aggregate_dimension(
            df_view, "balance_group", category_order=BALANCE_LABELS
        )
        fig_bal = build_conversion_bar_chart(
            bal_agg,
            category_col="balance_group",
            title="Conversion Performance by Account Balance Tier",
            subtitle="Engineered balance_group tiers (<€0 | €0 | €1–€1k | €1k–€5k | >€5k)",
            axis_label="Account Balance Group",
            benchmark_rate=view_kpis["conversion_rate"],
            benchmark_label="Active Benchmark" if is_filtered else "Portfolio Baseline",
            height=430,
        )
        render_plotly(fig_bal, key="exec_balance_tiers")

    # 3. Key Business Indicators Panel
    st.markdown("#### Key Operational & Portfolio Indicators")
    k1, k2, k3, k4 = st.columns(4, gap="medium")

    with k1:
        st.markdown(
            f"""
            <div class="section-card">
                <h4>📞 Outreach Intensity</h4>
                <p><strong>{view_kpis['avg_campaign']:.2f}</strong> avg contacts/client<br>
                Median: <strong>{view_kpis['median_campaign']:.0f}</strong> contact(s) • Max: <strong>{int(df_view['campaign'].max())}</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="section-card">
                <h4>📱 Known Channel Coverage</h4>
                <p><strong>{view_kpis['known_contact_pct']:.1f}%</strong> verified channel<br>
                ({int((df_view['contact'] != 'unknown').sum()):,} cellular/telephone records)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="section-card">
                <h4>🔁 Prior Campaign Exposure</h4>
                <p><strong>{view_kpis['prior_contacted_pct']:.2f}%</strong> previously contacted<br>
                ({int((df_view['pdays'] != -1).sum()):,} clients with pdays ≠ -1)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="section-card">
                <h4>🛡️ Debt-Free Client Share</h4>
                <p><strong>{view_kpis['debt_free_pct']:.1f}%</strong> no housing/personal/default<br>
                Balance range: <strong>€{int(df_view['balance'].min()):,}</strong> to <strong>€{int(df_view['balance'].max()):,}</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Dynamic Dimension Leaders Summary Table (Clean Wrapped HTML BI Table)
    dimensions_meta = [
        ("age_group", "Age Group", AGE_LABELS),
        ("job", "Occupation", None),
        ("balance_group", "Account Balance Tier", BALANCE_LABELS),
        ("housing", "Housing Loan Status", ["no", "yes"]),
        ("contact", "Contact Channel", CONTACT_ORDER),
        ("month", "Campaign Month", MONTH_ORDER),
        ("campaign_group", "Campaign Frequency", CAMPAIGN_LABELS),
        ("poutcome", "Previous Outcome", POUTCOME_ORDER),
    ]

    summary_rows = []
    for col, label, order in dimensions_meta:
        agg = aggregate_dimension(df_view, col, category_order=order)
        if not agg.empty:
            top_rate_row = agg.loc[agg["conversion_pct"].idxmax()]
            low_rate_row = agg.loc[agg["conversion_pct"].idxmin()]
            vol_row = agg.loc[agg["subscriptions"].idxmax()]
            summary_rows.append(
                {
                    "Analytical Dimension": label,
                    "Highest Conversion Segment": (
                        f"{top_rate_row[col]} ({top_rate_row['conversion_pct']:.2f}%; "
                        f"n={int(top_rate_row['records']):,})"
                    ),
                    "Lowest Conversion Segment": (
                        f"{low_rate_row[col]} ({low_rate_row['conversion_pct']:.2f}%; "
                        f"n={int(low_rate_row['records']):,})"
                    ),
                    "Subscription Volume Leader": (
                        f"{vol_row[col]} ({int(vol_row['subscriptions']):,} yes / "
                        f"{int(vol_row['records']):,} records)"
                    ),
                }
            )

    if summary_rows:
        st.markdown("##### Dynamic Segment Conversion Summary (Rate Leaders vs. Volume Leaders)")
        render_bi_table(pd.DataFrame(summary_rows))


# ---------------------------------------------------------------------------
# Section 2: Customer Segmentation
# ---------------------------------------------------------------------------
def render_customer_segmentation(
    df_view: pd.DataFrame,
    view_kpis: Dict[str, float],
    is_filtered: bool,
) -> None:
    st.markdown("### 👥 Customer Segmentation")
    st.caption(
        "Demographic conversion rates across lifecycle age bands, occupation, education, and marital status. "
        "Sample denominators (n) appear directly on each category label."
    )

    if len(df_view) == 0:
        st.info("No records match the current filter combination. Click 'Reset All Filters' in the sidebar.")
        return

    benchmark = view_kpis["conversion_rate"]
    bench_lbl = "Active Benchmark" if is_filtered else "Baseline"

    r1c1, r1c2 = st.columns(2, gap="medium")

    with r1c1:
        age_agg = aggregate_dimension(df_view, "age_group", category_order=AGE_LABELS)
        fig_age = build_conversion_bar_chart(
            age_agg,
            category_col="age_group",
            title="Conversion Rate by Age Group",
            subtitle=f"Lifecycle U-curve across age bands (n = {len(df_view):,})",
            axis_label="Age Group (Years)",
            benchmark_rate=benchmark,
            benchmark_label=bench_lbl,
            height=450,
        )
        render_plotly(fig_age, key="seg_age")

    with r1c2:
        job_agg = aggregate_dimension(df_view, "job", sort_by_rate=True)
        fig_job = build_conversion_bar_chart(
            job_agg,
            category_col="job",
            title="Conversion Rate by Occupation",
            subtitle="Ranked by conversion rate (%) with sample denominators",
            axis_label="Customer Occupation",
            benchmark_rate=benchmark,
            benchmark_label=bench_lbl,
            horizontal=True,
            height=450,
        )
        render_plotly(fig_job, key="seg_job")

    r2c1, r2c2 = st.columns(2, gap="medium")

    with r2c1:
        edu_agg = aggregate_dimension(
            df_view, "education", category_order=EDUCATION_ORDER
        )
        fig_edu = build_conversion_bar_chart(
            edu_agg,
            category_col="education",
            title="Conversion Rate by Education Level",
            subtitle="Primary, secondary, tertiary, and unknown records",
            axis_label="Education Level",
            benchmark_rate=benchmark,
            benchmark_label=bench_lbl,
            height=420,
        )
        render_plotly(fig_edu, key="seg_edu")

    with r2c2:
        mar_agg = aggregate_dimension(df_view, "marital", category_order=MARITAL_ORDER)
        fig_mar = build_conversion_bar_chart(
            mar_agg,
            category_col="marital",
            title="Conversion Rate by Marital Status",
            subtitle="Single, divorced, and married conversion performance",
            axis_label="Marital Status",
            benchmark_rate=benchmark,
            benchmark_label=bench_lbl,
            height=420,
        )
        render_plotly(fig_mar, key="seg_marital")

    with st.expander("📋 Inspect Detailed Customer Segmentation Metrics Table"):
        seg_choice = st.selectbox(
            "Select Demographic Dimension",
            options=["age_group", "job", "education", "marital", "balance_group"],
            format_func=lambda x: {
                "age_group": "Age Group",
                "job": "Occupation",
                "education": "Education Level",
                "marital": "Marital Status",
                "balance_group": "Account Balance Group",
            }[x],
            key="seg_table_selector",
        )
        seg_tbl = aggregate_dimension(df_view, seg_choice)
        seg_tbl = seg_tbl.sort_values("conversion_pct", ascending=False).rename(
            columns={
                seg_choice: "Segment",
                "records": "Records (n)",
                "share_pct": "Sample Share (%)",
                "subscriptions": "Subscriptions (yes)",
                "non_subscriptions": "Non-Subscriptions (no)",
                "conversion_pct": "Conversion Rate (%)",
                "avg_balance": "Average Balance (€)",
            }
        )
        render_bi_table(seg_tbl)


# ---------------------------------------------------------------------------
# Section 3: Campaign Performance
# ---------------------------------------------------------------------------
def render_campaign_performance(
    df_view: pd.DataFrame,
    view_kpis: Dict[str, float],
    is_filtered: bool,
) -> None:
    st.markdown("### 📈 Campaign Performance")
    st.caption(
        "Evaluation of seasonal monthly conversion trends, contact channel effectiveness, "
        "contact frequency decay, and prior campaign outcome carry-over."
    )

    if len(df_view) == 0:
        st.info("No records match the current filter combination. Click 'Reset All Filters' in the sidebar.")
        return

    benchmark = view_kpis["conversion_rate"]
    bench_lbl = "Active Benchmark" if is_filtered else "Baseline"

    # 1. Full-Width Dual-Axis Monthly Trend Chart
    month_agg = aggregate_dimension(df_view, "month", category_order=MONTH_ORDER)
    fig_month = build_monthly_dual_axis_chart(
        month_agg, benchmark_rate=benchmark, total_n=len(df_view)
    )
    render_plotly(fig_month, key="camp_monthly")

    # Use spacious 2-column grid + full-width/balanced row so charts never feel cramped
    c1, c2 = st.columns(2, gap="medium")

    with c1:
        contact_agg = aggregate_dimension(
            df_view, "contact", category_order=CONTACT_ORDER
        )
        fig_contact = build_conversion_bar_chart(
            contact_agg,
            category_col="contact",
            title="Contact Method Effectiveness",
            subtitle="Verified channels vs. 'unknown' CRM records",
            axis_label="Contact Method",
            benchmark_rate=benchmark,
            benchmark_label=bench_lbl,
            height=420,
        )
        render_plotly(fig_contact, key="camp_contact")

    with c2:
        freq_agg = aggregate_dimension(
            df_view, "campaign_group", category_order=CAMPAIGN_LABELS
        )
        fig_freq = build_conversion_bar_chart(
            freq_agg,
            category_col="campaign_group",
            title="Campaign Frequency Analysis",
            subtitle="Observed conversion across repeat contact bands",
            axis_label="Contacts per Customer (campaign_group)",
            benchmark_rate=benchmark,
            benchmark_label=bench_lbl,
            height=420,
        )
        render_plotly(fig_freq, key="camp_frequency")

    c3, c4 = st.columns([1.15, 1.0], gap="medium")

    with c3:
        pout_agg = aggregate_dimension(
            df_view, "poutcome", category_order=POUTCOME_ORDER
        )
        fig_pout = build_conversion_bar_chart(
            pout_agg,
            category_col="poutcome",
            title="Previous Campaign Outcome Analysis",
            subtitle="Conversion rate across recorded prior campaign outcomes",
            axis_label="Prior Campaign Outcome (poutcome)",
            benchmark_rate=benchmark,
            benchmark_label=bench_lbl,
            height=420,
        )
        render_plotly(fig_pout, key="camp_poutcome")

    with c4:
        upto3 = df_view[df_view["campaign"] <= 3]
        over3 = df_view[df_view["campaign"] >= 4]
        upto3_rec_share = (
            (len(upto3) / len(df_view) * 100.0) if len(df_view) > 0 else 0.0
        )
        total_subs = int(df_view["subscribed"].sum())
        upto3_sub_share = (
            (upto3["subscribed"].sum() / total_subs * 100.0)
            if total_subs > 0
            else 0.0
        )
        upto3_rate = (
            float(upto3["subscribed"].mean() * 100.0) if len(upto3) > 0 else 0.0
        )
        over3_rate = (
            float(over3["subscribed"].mean() * 100.0) if len(over3) > 0 else 0.0
        )

        st.markdown(
            f"""
            <div class="section-card" style="height: 100%; display: flex; flex-direction: column; justify-content: center;">
                <h4>🔎 Campaign Frequency &amp; Prior-Outcome Takeaways (n = {len(df_view):,})</h4>
                <ul>
                    <li><strong>1–3 Contacts Efficiency:</strong> Accounts for <strong>{len(upto3):,} records ({upto3_rec_share:.2f}%)</strong>
                    and captures <strong>{int(upto3['subscribed'].sum()):,} subscriptions ({upto3_sub_share:.2f}% of conversions)</strong>
                    at a <strong>{upto3_rate:.2f}%</strong> conversion rate.</li>
                    <li><strong>4+ Contacts Diminishing Yield:</strong> Covers <strong>{len(over3):,} records ({100.0 - upto3_rec_share:.2f}%)</strong>
                    at an observed conversion rate of only <strong>{over3_rate:.2f}%</strong>.</li>
                    <li><strong>Warm Relationship Lift:</strong> Clients with prior campaign <code>success</code> convert dramatically higher than
                    uncontacted (<code>unknown</code>) or previously unsuccessful prospects, making warm leads top priority for re-engagement.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Section 4: Sensitivity Analysis (Full-Dataset vs Filtered Explicitly Separated)
# ---------------------------------------------------------------------------
def render_sensitivity_analysis(
    df_full: pd.DataFrame,
    df_view: pd.DataFrame,
    is_filtered: bool,
) -> None:
    st.markdown("### 🧪 Sensitivity Analysis")
    st.caption(
        "Empirical evaluation of how alternative missing-data and outlier-handling assumptions "
        "impact headline conversion rates and financial balance distributions."
    )

    full_sens = compute_sensitivity_metrics(df_full)

    st.markdown(
        f"""
        <div class="scope-banner-full">
            <strong>🏛️ Part A — Full-Dataset Methodological Sensitivity Benchmark (Invariant N = {full_sens['n_total']:,})</strong><br>
            These benchmark calculations evaluate global data-preprocessing decisions across the complete,
            unfiltered dataset and remain invariant when sidebar filters change. Compare against
            <strong>Part B</strong> below to inspect how your active sidebar filter subset behaves under the same assumptions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    s1, s2, s3, s4 = st.columns(4, gap="medium")
    with s1:
        st.markdown(
            f"""
            <div class="kpi-card accent-navy">
                <div class="kpi-label">Full Baseline Conversion</div>
                <div class="kpi-value">{full_sens['baseline_rate']:.2f}%</div>
                <div class="kpi-sub"><span class="delta-neutral">{full_sens['baseline_subs']:,} / {full_sens['n_total']:,} records</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f"""
            <div class="kpi-card accent-teal">
                <div class="kpi-label">Excl. Unknown Contact</div>
                <div class="kpi-value">{full_sens['known_rate']:.2f}%</div>
                <div class="kpi-sub"><span class="delta-pos">+{full_sens['known_delta_pp']:.2f} pp</span><span>(n={full_sens['known_n']:,})</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            f"""
            <div class="kpi-card accent-amber">
                <div class="kpi-label">Balance IQR Inliers</div>
                <div class="kpi-value">{full_sens['inliers_rate']:.2f}%</div>
                <div class="kpi-sub"><span class="delta-neutral">n={full_sens['inliers_n']:,}</span><span>• Mean €{full_sens['inliers_mean_bal']:,.2f}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            f"""
            <div class="kpi-card accent-emerald">
                <div class="kpi-label">Balance IQR Outliers</div>
                <div class="kpi-value">{full_sens['outliers_rate']:.2f}%</div>
                <div class="kpi-sub"><span class="delta-pos">+{full_sens['outliers_rate'] - full_sens['inliers_rate']:.2f} pp vs inliers</span><span>(n={full_sens['outliers_n']:,})</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_a, col_b = st.columns([1.15, 1.0], gap="medium")

    # Chart 1: Alternative Processing Assumptions (Upright 2-line labels, no tilted overlap)
    with col_a:
        comp_df = full_sens["comparison_table"]
        upright_labels = [
            f"<b>Baseline</b><br><span style='font-size:10px;color:#64748B'>All ({format_compact_count(int(comp_df.loc[0, 'Records (n)']))})</span>",
            f"<b>Known Contact</b><br><span style='font-size:10px;color:#64748B'>Excl. Unk ({format_compact_count(int(comp_df.loc[1, 'Records (n)']))})</span>",
            f"<b>IQR Inliers</b><br><span style='font-size:10px;color:#64748B'>Balance ({format_compact_count(int(comp_df.loc[2, 'Records (n)']))})</span>",
            f"<b>IQR Outliers</b><br><span style='font-size:10px;color:#64748B'>Balance ({format_compact_count(int(comp_df.loc[3, 'Records (n)']))})</span>",
            f"<b>Prior Contact</b><br><span style='font-size:10px;color:#64748B'>pdays≠-1 ({format_compact_count(int(comp_df.loc[4, 'Records (n)']))})</span>",
        ]

        fig_assump = go.Figure()
        fig_assump.add_trace(
            go.Bar(
                x=upright_labels,
                y=comp_df["Conversion (%)"],
                marker=dict(
                    color=[
                        COLORS["navy"],
                        COLORS["teal"],
                        COLORS["slate"],
                        COLORS["emerald"],
                        COLORS["primary"],
                    ],
                    cornerradius=5,
                ),
                text=[f"{r:.2f}%" for r in comp_df["Conversion (%)"]],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11.5, color="#0F172A"),
                customdata=np.stack(
                    [
                        comp_df["Processing Assumption"],
                        comp_df["Records (n)"],
                        comp_df["Share (%)"],
                        comp_df["Subscriptions"],
                        comp_df["Delta vs Base (pp)"],
                        comp_df["Mean Balance (€)"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Conversion Rate: <b>%{y:.2f}%</b> (%{customdata[4]:+.2f} pp vs baseline)<br>"
                    "Records Retained: <b>%{customdata[1]:,}</b> (%{customdata[2]:.2f}% of dataset)<br>"
                    "Subscriptions: <b>%{customdata[3]:,}</b><br>"
                    "Mean Balance: <b>€%{customdata[5]:,.2f}</b>"
                    "<extra></extra>"
                ),
                showlegend=False,
            )
        )
        fig_assump.add_hline(
            y=full_sens["baseline_rate"],
            line_dash="dash",
            line_color=COLORS["amber"],
            line_width=1.8,
            layer="below",
        )
        fig_assump.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color=COLORS["amber"], width=2, dash="dash"),
                name=f"Full Baseline ({full_sens['baseline_rate']:.2f}%)",
            )
        )
        apply_clean_chart_layout(
            fig_assump,
            title="Conversion Under Processing Assumptions",
            subtitle="Rate sensitivity if unknown channels or outliers are dropped",
            height=445,
            x_title="Preprocessing Assumption Scenario",
            y_title="Conversion Rate (%)",
            show_legend=True,
            top_margin=112,
            bottom_margin=68,
        )
        fig_assump.update_xaxes(tickangle=0)
        fig_assump.update_yaxes(
            range=[0, float(comp_df["Conversion (%)"].max()) * 1.24]
        )
        render_plotly(fig_assump, key="sens_assumptions_bar")

    # Chart 2: Balance 1.5 x IQR Inliers vs Outliers (Bottom Legend -> Zero Subtitle Collision!)
    with col_b:
        group_labels = [
            f"<b>IQR Inliers</b><br><span style='font-size:10px;color:#64748B'>€{full_sens['lower_fence']:,.0f} to €{full_sens['upper_fence']:,.0f} (n={full_sens['inliers_n']:,})</span>",
            f"<b>IQR Outliers</b><br><span style='font-size:10px;color:#64748B'>Outside Fences (n={full_sens['outliers_n']:,})</span>",
        ]

        fig_iqr = make_subplots(specs=[[{"secondary_y": True}]])
        fig_iqr.add_trace(
            go.Bar(
                x=group_labels,
                y=[full_sens["inliers_rate"], full_sens["outliers_rate"]],
                name="Conversion Rate (%, left axis)",
                marker=dict(color=COLORS["emerald"], cornerradius=5),
                width=0.34,
                offset=-0.19,
                text=[f"{full_sens['inliers_rate']:.2f}%", f"{full_sens['outliers_rate']:.2f}%"],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11.5, color="#0F172A"),
                customdata=np.stack(
                    [
                        [full_sens["inliers_n"], full_sens["outliers_n"]],
                        [full_sens["inliers_subs"], full_sens["outliers_subs"]],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Conversion Rate: <b>%{y:.2f}%</b><br>"
                    "Subscriptions: <b>%{customdata[1]:,}</b> / <b>%{customdata[0]:,}</b> records"
                    "<extra></extra>"
                ),
            ),
            secondary_y=False,
        )
        fig_iqr.add_trace(
            go.Bar(
                x=group_labels,
                y=[full_sens["inliers_mean_bal"], full_sens["outliers_mean_bal"]],
                name="Mean Balance (€, right axis)",
                marker=dict(color=COLORS["amber"], cornerradius=5),
                width=0.34,
                offset=0.19,
                text=[
                    f"€{full_sens['inliers_mean_bal']:,.0f}",
                    f"€{full_sens['outliers_mean_bal']:,.0f}",
                ],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11.5, color="#0F172A"),
                hovertemplate=(
                    "<b>%{x}</b><br>Mean Account Balance: <b>€%{y:,.2f}</b><extra></extra>"
                ),
            ),
            secondary_y=True,
        )
        apply_clean_chart_layout(
            fig_iqr,
            title="Balance 1.5×IQR Inliers vs. Outliers",
            subtitle=f"Fences: [€{full_sens['lower_fence']:,.0f}, €{full_sens['upper_fence']:,.0f}] • Q1=€{full_sens['q1']:,.0f} • Q3=€{full_sens['q3']:,.0f}",
            height=445,
            x_title="Tukey 1.5×IQR Balance Classification",
            y_title="Conversion Rate (%)",
            show_legend=True,
            top_margin=112,
            bottom_margin=68,
            right_margin=64,
        )
        fig_iqr.update_yaxes(
            range=[0, max(full_sens["outliers_rate"], 18.0) * 1.28],
            secondary_y=False,
            automargin=True,
        )
        fig_iqr.update_yaxes(
            title_text="Mean Balance (€)",
            range=[0, max(full_sens["outliers_mean_bal"], 1000.0) * 1.28],
            secondary_y=True,
            showgrid=False,
            automargin=True,
        )
        render_plotly(fig_iqr, key="sens_iqr_comparison")

    st.markdown("##### Full-Dataset Sensitivity Comparison Matrix")
    render_bi_table(full_sens["comparison_table"])

    # Part B: Filtered Dashboard Comparison
    if not is_filtered:
        st.markdown(
            """
            <div class="scope-banner-filtered">
                <strong>🎛️ Part B — Active Filtered Subset Sensitivity Check:</strong>
                Sidebar filters are currently at the full-dataset baseline (45,211 records), so active view metrics
                equal the Part A benchmark above. Select any filter in the sidebar to compare subset sensitivity side-by-side against the full-dataset benchmark.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif len(df_view) == 0:
        st.warning(
            "Part B — Active Filtered Subset currently contains 0 records. Adjust sidebar filters to compare filtered sensitivity against the Full-Dataset Benchmark above."
        )
    else:
        filt_sens = compute_sensitivity_metrics(df_view)
        st.markdown(
            f"""
            <div class="scope-banner-filtered">
                <strong>🎛️ Part B — Active Filtered Dashboard Subset Comparison (Filtered n = {filt_sens['n_total']:,} vs. Full N = {full_sens['n_total']:,})</strong><br>
                The metrics below apply the exact same sensitivity checks strictly within your active sidebar selection,
                distinct from the invariant full-dataset benchmark in Part A.
            </div>
            """,
            unsafe_allow_html=True,
        )
        side_by_side = pd.DataFrame(
            [
                {
                    "Scenario": "Subset Baseline",
                    "Full Dataset Rate (%)": round(full_sens["baseline_rate"], 2),
                    "Full Dataset (n)": full_sens["n_total"],
                    "Filtered View Rate (%)": round(filt_sens["baseline_rate"], 2),
                    "Filtered View (n)": filt_sens["n_total"],
                    "Filtered vs Full (pp)": round(
                        filt_sens["baseline_rate"] - full_sens["baseline_rate"], 2
                    ),
                },
                {
                    "Scenario": "Exclude Unknown Contact",
                    "Full Dataset Rate (%)": round(full_sens["known_rate"], 2),
                    "Full Dataset (n)": full_sens["known_n"],
                    "Filtered View Rate (%)": round(filt_sens["known_rate"], 2),
                    "Filtered View (n)": filt_sens["known_n"],
                    "Filtered vs Full (pp)": round(
                        filt_sens["known_rate"] - full_sens["known_rate"], 2
                    ),
                },
                {
                    "Scenario": "Balance 1.5×IQR Inliers",
                    "Full Dataset Rate (%)": round(full_sens["inliers_rate"], 2),
                    "Full Dataset (n)": full_sens["inliers_n"],
                    "Filtered View Rate (%)": round(filt_sens["inliers_rate"], 2),
                    "Filtered View (n)": filt_sens["inliers_n"],
                    "Filtered vs Full (pp)": round(
                        filt_sens["inliers_rate"] - full_sens["inliers_rate"], 2
                    ),
                },
                {
                    "Scenario": "Balance 1.5×IQR Outliers",
                    "Full Dataset Rate (%)": round(full_sens["outliers_rate"], 2),
                    "Full Dataset (n)": full_sens["outliers_n"],
                    "Filtered View Rate (%)": round(filt_sens["outliers_rate"], 2),
                    "Filtered View (n)": filt_sens["outliers_n"],
                    "Filtered vs Full (pp)": round(
                        filt_sens["outliers_rate"] - full_sens["outliers_rate"], 2
                    ),
                },
            ]
        )
        render_bi_table(side_by_side)


# ---------------------------------------------------------------------------
# Section 5: Business Insights and Recommendations
# ---------------------------------------------------------------------------
def render_business_insights(df_full: pd.DataFrame) -> None:
    st.markdown("### 💡 Business Insights and Recommendations")
    st.caption(
        "Evidence-based strategic recommendations derived dynamically from the dataset, "
        "framed strictly within observational scope without unsupported causal claims."
    )

    n_all = len(df_full)
    subs_all = int(df_full["subscribed"].sum())
    base_rate = float(df_full["subscribed"].mean() * 100.0)

    age_rates = df_full.groupby("age_group", observed=False)["subscribed"].agg(["count", "sum", "mean"])
    rate_60 = float(age_rates.loc["60+", "mean"] * 100.0)
    n_60 = int(age_rates.loc["60+", "count"])
    rate_18_29 = float(age_rates.loc["18-29", "mean"] * 100.0)
    subs_30_39 = int(age_rates.loc["30-39", "sum"])
    n_30_39 = int(age_rates.loc["30-39", "count"])

    job_rates = df_full.groupby("job", observed=False)["subscribed"].agg(["count", "sum", "mean"])
    student_rate = float(job_rates.loc["student", "mean"] * 100.0)
    retired_rate = float(job_rates.loc["retired", "mean"] * 100.0)
    mgmt_subs = int(job_rates.loc["management", "sum"])
    blue_rate = float(job_rates.loc["blue-collar", "mean"] * 100.0)

    pout_rates = df_full.groupby("poutcome", observed=False)["subscribed"].agg(["count", "sum", "mean"])
    p_succ_rate = float(pout_rates.loc["success", "mean"] * 100.0)
    p_succ_subs = int(pout_rates.loc["success", "sum"])
    p_succ_n = int(pout_rates.loc["success", "count"])

    cont_rates = df_full.groupby("contact", observed=False)["subscribed"].agg(["count", "sum", "mean"])
    cell_rate = float(cont_rates.loc["cellular", "mean"] * 100.0)
    tel_rate = float(cont_rates.loc["telephone", "mean"] * 100.0)
    unk_rate = float(cont_rates.loc["unknown", "mean"] * 100.0)
    unk_share = float(cont_rates.loc["unknown", "count"] / n_all * 100.0)

    month_rates = df_full.groupby("month", observed=False)["subscribed"].agg(["count", "sum", "mean"])
    may_share = float(month_rates.loc["may", "count"] / n_all * 100.0)
    may_rate = float(month_rates.loc["may", "mean"] * 100.0)
    may_subs = int(month_rates.loc["may", "sum"])
    mar_rate = float(month_rates.loc["mar", "mean"] * 100.0)
    mar_n = int(month_rates.loc["mar", "count"])
    sep_rate = float(month_rates.loc["sep", "mean"] * 100.0)
    oct_rate = float(month_rates.loc["oct", "mean"] * 100.0)
    dec_rate = float(month_rates.loc["dec", "mean"] * 100.0)

    c1_3 = df_full[df_full["campaign"] <= 3]
    c4_plus = df_full[df_full["campaign"] >= 4]
    c7_plus = df_full[df_full["campaign"] >= 7]
    c1_3_share = len(c1_3) / n_all * 100.0
    c1_3_sub_share = c1_3["subscribed"].sum() / subs_all * 100.0
    c1_3_rate = float(c1_3["subscribed"].mean() * 100.0)
    c4_rate = float(c4_plus["subscribed"].mean() * 100.0)
    c7_rate = float(c7_plus["subscribed"].mean() * 100.0)

    no_housing_rate = float(df_full[df_full["housing"] == "no"]["subscribed"].mean() * 100.0)
    yes_housing_rate = float(df_full[df_full["housing"] == "yes"]["subscribed"].mean() * 100.0)

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.markdown(
            f"""
            <div class="section-card">
                <h4>🎯 1. Customer Targeting Opportunities</h4>
                <ul>
                    <li><strong>Prioritise Prior Campaign Responders:</strong> Clients with recorded prior campaign success
                    (<code>poutcome = 'success'</code>) show an observed conversion rate of <strong>{p_succ_rate:.2f}%</strong>
                    (<strong>{p_succ_subs:,} / {p_succ_n:,}</strong> records)—more than 5× the <strong>{base_rate:.2f}%</strong> portfolio baseline.
                    Re-engagement lists should rank these warm relationships first while accounting for potential product differences.</li>
                    <li><strong>Balance Rate Efficiency vs. Core Volume:</strong> Lifecycle conversion follows a pronounced U-curve—ages
                    <strong>60+ ({rate_60:.2f}%, n={n_60:,})</strong> and <strong>18–29 ({rate_18_29:.2f}%)</strong> alongside <strong>students ({student_rate:.2f}%)</strong>
                    and <strong>retirees ({retired_rate:.2f}%)</strong> convert at the highest rates, whereas ages <strong>30–39 ({subs_30_39:,} subscriptions
                    across {n_30_39:,} records)</strong> and <strong>management ({mgmt_subs:,} subscriptions)</strong> deliver peak absolute volume
                    (compared with <strong>{blue_rate:.2f}%</strong> in blue-collar segments).</li>
                    <li><strong>Liquidity &amp; Debt Profile Alignment:</strong> Clients without housing loans convert at <strong>{no_housing_rate:.2f}%</strong>
                    (vs. <strong>{yes_housing_rate:.2f}%</strong> with housing loans), and Medium/High balance tiers outperform negative/zero balances.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="section-card">
                <h4>🔁 3. Campaign Frequency Recommendations</h4>
                <ul>
                    <li><strong>Pilot a Controlled 3-Contact Cap:</strong> Customers receiving <strong>1–3 contacts</strong> represent
                    <strong>{c1_3_share:.2f}%</strong> of outreach (<strong>{len(c1_3):,}</strong> records) and account for
                    <strong>{c1_3_sub_share:.2f}%</strong> of all subscriptions (<strong>{int(c1_3['subscribed'].sum()):,} / {subs_all:,}</strong>)
                    at a <strong>{c1_3_rate:.2f}%</strong> conversion rate.</li>
                    <li><strong>Reallocate Low-Yield Repeat Dialing:</strong> Records with <strong>4+ contacts</strong> consume
                    <strong>{100.0 - c1_3_share:.2f}%</strong> of customer outreach (<strong>{len(c4_plus):,}</strong> records) but convert at only
                    <strong>{c4_rate:.2f}%</strong>—dropping to <strong>{c7_rate:.2f}%</strong> at <strong>7+ contacts</strong>.</li>
                    <li><strong>Controlled A/B Validation:</strong> Because lower observed conversion at 4+ calls can reflect hesitant-prospect
                    selection effects as well as call fatigue, validate a 3-call ceiling via randomized holdout testing before enterprise enforcement.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="section-card">
                <h4>📞 2. Contact Strategy Recommendations</h4>
                <ul>
                    <li><strong>Strengthen Verified Cellular &amp; Telephone Capture:</strong> Recorded <strong>cellular ({cell_rate:.2f}%)</strong>
                    and <strong>telephone ({tel_rate:.2f}%)</strong> contacts substantially outperform records logged as
                    <code>contact = 'unknown'</code> (<strong>{unk_rate:.2f}%</strong> across <strong>{unk_share:.2f}%</strong> of the dataset).
                    Enforcing mandatory channel logging in CRM workflows will clarify true channel ROI and reduce missing-data ambiguity.</li>
                    <li><strong>Test Seasonal Pacing &amp; Capacity Rebalancing:</strong> High-volume <strong>May</strong> concentrates
                    <strong>{may_share:.2f}%</strong> of all outreach (<strong>{may_subs:,}</strong> subscriptions) at the lowest monthly conversion rate
                    (<strong>{may_rate:.2f}%</strong>), contrasting sharply with lower-volume windows in <strong>March ({mar_rate:.2f}%, n={mar_n:,})</strong>,
                    <strong>December ({dec_rate:.2f}%)</strong>, <strong>September ({sep_rate:.2f}%)</strong>, and <strong>October ({oct_rate:.2f}%)</strong>.</li>
                    <li><strong>Guard Against Small-Denominator Extrapolation:</strong> Because peak-rate months have smaller sample denominators,
                    gradually pilot shifting a modest portion of May call capacity toward spring/autumn windows rather than assuming high conversion scales linearly.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="section-card">
                <h4>⚠️ 4. Analytical Limitations &amp; Methodological Safeguards</h4>
                <ul>
                    <li><strong>Observational Design (No Unsupported Causal Claims):</strong> All dashboard patterns represent historical
                    <em>associations</em> across May 2008–November 2010 outreach, not causal treatment effects. Operational changes
                    must be verified through controlled experiments (A/B tests).</li>
                    <li><strong>Ex-Post Call Duration Leakage:</strong> Call <code>duration</code> is intentionally excluded from pre-call
                    segmentation filters and targeting recommendations because call length is only observable <em>after</em> a call ends
                    (and <code>duration = 0</code> deterministically yields non-subscription), making it invalid for pre-call lead scoring.</li>
                    <li><strong>Unadjusted Bivariate Confounding:</strong> Two-way segment conversion rates do not isolate overlapping effects
                    (e.g., retirees overlapping with age 60+ and housing-debt-free status).</li>
                    <li><strong>Missing Macroeconomic &amp; Year Identifiers:</strong> The raw 17-column dataset lacks explicit calendar-year stamps
                    and macroeconomic indicators (such as Euribor interest rate shifts during the 2008–2010 financial cycle).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="caution-banner">
            <strong>📌 Epistemic &amp; Governance Note:</strong> Descriptive BI segmentation identifies <em>where</em> historical conversion
            was highest and lowest, not <em>why</em> an individual customer subscribed. Treat segment lift, contact caps,
            and seasonal reallocation as testable hypotheses for randomized campaign pilots.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()

    csv_path = resolve_dataset_path()
    dataset_label = csv_path.name
    try:
        df_full, audit_stats = load_and_preprocess_data(str(csv_path))
    except Exception as exc:
        st.error(
            f"⚠️ **Dataset Loading Error:** {exc}\n\n"
            f"Expected file `{DATASET_FILENAME}` inside the project folder using relative path `./{DATASET_FILENAME}`."
        )
        st.info(
            "Place `bank-full-proper-csv.csv` in the `Bank_Marketing_Streamlit` folder and refresh, "
            "or upload a valid CSV below for immediate interactive recovery."
        )
        uploaded = st.file_uploader(
            "Upload bank-full-proper-csv.csv", type=["csv"], key="fallback_uploader"
        )
        if uploaded is None:
            st.stop()
        try:
            df_full, audit_stats = preprocess_dataframe(pd.read_csv(uploaded))
            dataset_label = f"{uploaded.name} (uploaded)"
        except Exception as upload_exc:
            st.error(f"⚠️ **Uploaded CSV Validation Error:** {upload_exc}")
            st.stop()

    options_map = {col: get_ordered_options(df_full, col) for _, _, col in FILTER_CONFIG}
    baseline_kpis = compute_kpis(df_full)

    df_filtered, is_filtered, active_filter_summaries, layout_mode = render_sidebar(
        df_full, options_map
    )
    filtered_kpis = compute_kpis(df_filtered)

    # Header Banner
    st.markdown(
        f"""
        <div class="dashboard-banner">
            <h1>🏦 Bank Marketing Performance Analysis</h1>
            <p>Portuguese Retail Banking Direct Telemarketing Analytics • Customer Segmentation, Campaign Effectiveness &amp; Methodological Sensitivity</p>
            <div class="provenance-bar">
                <span class="prov-pill">📂 Dataset: {html.escape(dataset_label)} ({audit_stats['clean_rows']:,} validated records)</span>
                <span class="prov-pill">🎯 Baseline Conversion: {baseline_kpis['conversion_rate']:.2f}% ({int(baseline_kpis['total_subscriptions']):,} subscriptions)</span>
                <span class="prov-pill">💶 Baseline Mean Balance: €{baseline_kpis['avg_balance']:,.2f} (Median: €{baseline_kpis['median_balance']:,.2f})</span>
                <span class="prov-pill">✅ Formal Nulls: {audit_stats['formal_nulls']} | Duplicates: {audit_stats['duplicate_rows']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top 4 Dynamic KPI Cards
    render_kpi_cards(filtered_kpis, baseline_kpis, is_filtered)

    # Clean HTML Filter Status Bar (No raw markdown asterisks!)
    if len(df_filtered) == 0:
        st.warning(
            "⚠️ **Zero Matching Customer Records:** No records satisfy the current combination of sidebar filters "
            f"({', '.join(active_filter_summaries)}). Broaden your selection or click **🔄 Reset All Filters** in the sidebar."
        )
    else:
        if is_filtered:
            active_tags_str = html.escape(", ".join(active_filter_summaries))
            status_html = (
                f"🟢 <strong>Filtered View Active ({active_tags_str}):</strong> Displaying "
                f"<strong>{len(df_filtered):,}</strong> of <strong>{len(df_full):,}</strong> records "
                f"(<strong>{len(df_filtered) / len(df_full) * 100.0:.1f}%</strong> of portfolio)"
            )
        else:
            status_html = (
                f"🏛️ <strong>Unfiltered Baseline View:</strong> Displaying all "
                f"<strong>{len(df_full):,}</strong> validated customer records (100.0% of portfolio)"
            )

        st.markdown(
            f"""
            <div class="filter-status-bar">
                <span>{status_html}</span>
                <span>Sensitivity Benchmark preserves full-dataset reference integrity (N = {len(df_full):,})</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Render Five Dashboard Analytical Sections
    if layout_mode == "Tabbed Sections":
        tabs = st.tabs(
            [
                "1. Executive Overview",
                "2. Customer Segmentation",
                "3. Campaign Performance",
                "4. Sensitivity Analysis",
                "5. Business Insights & Recommendations",
            ]
        )
        with tabs[0]:
            render_executive_overview(df_filtered, filtered_kpis, is_filtered)
        with tabs[1]:
            render_customer_segmentation(df_filtered, filtered_kpis, is_filtered)
        with tabs[2]:
            render_campaign_performance(df_filtered, filtered_kpis, is_filtered)
        with tabs[3]:
            render_sensitivity_analysis(df_full, df_filtered, is_filtered)
        with tabs[4]:
            render_business_insights(df_full)
    else:
        render_executive_overview(df_filtered, filtered_kpis, is_filtered)
        st.divider()
        render_customer_segmentation(df_filtered, filtered_kpis, is_filtered)
        st.divider()
        render_campaign_performance(df_filtered, filtered_kpis, is_filtered)
        st.divider()
        render_sensitivity_analysis(df_full, df_filtered, is_filtered)
        st.divider()
        render_business_insights(df_full)


if __name__ == "__main__":
    main()
