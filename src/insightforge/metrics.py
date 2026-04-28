"""Pandas-based metrics computation for the sales dataset."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def sales_by_period(df: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    """Aggregate sales by time period (M=monthly, W=weekly, Q=quarterly)."""
    out = (
        df.set_index("Date")
        .resample(freq)["Sales"]
        .agg(["sum", "mean", "median", "std", "count"])
        .reset_index()
        .rename(
            columns={"sum": "total_sales", "mean": "avg_sale", "count": "txn_count"}
        )
    )
    out["period"] = out["Date"].dt.to_period(freq).astype(str)
    return out


def sales_by_product(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Total sales per product, sorted descending."""
    return (
        df.groupby("Product", as_index=False)["Sales"]
        .agg(
            total_sales="sum",
            avg_sale="mean",
            median_sale="median",
            std_sale="std",
            txn_count="count",
        )
        .sort_values("total_sales", ascending=False)
        .head(top_n)
    )


def sales_by_region(df: pd.DataFrame) -> pd.DataFrame:
    """Total sales per region."""
    return (
        df.groupby("Region", as_index=False)["Sales"]
        .agg(
            total_sales="sum",
            avg_sale="mean",
            median_sale="median",
            std_sale="std",
            txn_count="count",
        )
        .sort_values("total_sales", ascending=False)
    )


def customer_segments(
    df: pd.DataFrame,
    age_bins: List[int] | None = None,
) -> pd.DataFrame:
    """Segment customers by age bucket and gender with sales stats."""
    if age_bins is None:
        age_bins = [0, 25, 35, 45, 55, 100]

    tmp = df.copy()
    tmp["age_group"] = pd.cut(tmp["Customer_Age"], bins=age_bins)
    return (
        tmp.groupby(["age_group", "Customer_Gender"], as_index=False, observed=True)[
            "Sales"
        ]
        .agg(total_sales="sum", avg_sale="mean", txn_count="count")
        .sort_values("total_sales", ascending=False)
    )


def satisfaction_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Overall and per-dimension satisfaction stats."""
    sat = df["Customer_Satisfaction"].dropna()
    result: Dict[str, Any] = {
        "overall": {
            "mean": float(sat.mean()),
            "median": float(sat.median()),
            "std": float(sat.std()),
        },
    }

    if "Region" in df.columns:
        result["by_region"] = (
            df.groupby("Region", as_index=False)["Customer_Satisfaction"]
            .agg(avg_satisfaction="mean", median_satisfaction="median")
            .sort_values("avg_satisfaction", ascending=False)
            .to_dict(orient="records")
        )

    if "Product" in df.columns:
        result["by_product"] = (
            df.groupby("Product", as_index=False)["Customer_Satisfaction"]
            .agg(avg_satisfaction="mean", median_satisfaction="median")
            .sort_values("avg_satisfaction", ascending=False)
            .to_dict(orient="records")
        )

    return result


def descriptive_stats(df: pd.DataFrame, column: str = "Sales") -> Dict[str, float]:
    """Return key descriptive statistics for a numeric column."""
    s = df[column].dropna()
    return {
        "mean": float(s.mean()),
        "median": float(s.median()),
        "std": float(s.std()),
        "min": float(s.min()),
        "max": float(s.max()),
        "q25": float(np.percentile(s, 25)),
        "q75": float(np.percentile(s, 75)),
        "count": int(len(s)),
    }
