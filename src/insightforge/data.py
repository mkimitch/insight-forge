"""Data loading utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from insightforge.config import CSV_PATH


def load_sales_data(path: Path = CSV_PATH) -> pd.DataFrame:
    """Load the sales CSV and parse dates."""
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
    df["Customer_Age"] = pd.to_numeric(df["Customer_Age"], errors="coerce")
    df["Customer_Satisfaction"] = pd.to_numeric(
        df["Customer_Satisfaction"], errors="coerce"
    )
    df = df.dropna(subset=["Date", "Sales"])
    return df
