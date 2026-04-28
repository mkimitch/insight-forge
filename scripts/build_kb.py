#!/usr/bin/env python3
"""Offline knowledge-base builder: CSV → artifacts/metrics.json + artifacts/docs.jsonl.

Run once (or whenever the source data changes) to regenerate the precomputed
aggregates and the natural-language fact documents consumed by the RAG chain.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return None
        return float(x)
    except Exception:
        return None


def _money(x: Any) -> str:
    v = _safe_float(x)
    if v is None:
        return "N/A"
    return f"${v:,.2f}"


def _pct(x: Any) -> str:
    v = _safe_float(x)
    if v is None:
        return "N/A"
    return f"{v:.1f}%"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_metrics_and_docs(
    df: pd.DataFrame,
    source_name: str,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute all metric aggregates and generate retrieval fact documents.

    Reads a sales DataFrame, computes overall, monthly, yearly, regional,
    product, satisfaction, and demographic aggregates, then serialises each
    statistic as a short human-readable document suitable for the RAG retriever.

    Args:
        df: Raw sales DataFrame (must contain at least Date and Sales columns).
        source_name: Filename of the source CSV, embedded in every output record.

    Returns:
        A (metrics, docs) tuple where metrics is the nested dict written to
        metrics.json and docs is the list of dicts written to docs.jsonl.
    """
    # ---- Normalize / validate expected columns (be tolerant) ----
    cols = {c.lower(): c for c in df.columns}

    def col(name: str) -> Optional[str]:
        return cols.get(name.lower())

    date_col = col("Date") or col("date")
    sales_col = col("Sales") or col("sales")

    if not date_col or not sales_col:
        raise ValueError(
            f"Expected at least Date + Sales columns. Found columns: {list(df.columns)}"
        )

    # Parse dates + add month key
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])

    df["__month"] = df[date_col].dt.to_period("M").astype(str)

    # Optional dimensions
    product_col = col("Product")
    region_col = col("Region")
    age_col = col("Customer_Age")
    gender_col = col("Customer_Gender")
    sat_col = col("Customer_Satisfaction")

    # Ensure sales numeric
    df[sales_col] = pd.to_numeric(df[sales_col], errors="coerce")
    df = df.dropna(subset=[sales_col])

    row_count = int(len(df))
    date_min = df[date_col].min()
    date_max = df[date_col].max()

    # ---- Aggregates (metrics.json) ----
    overall_sales = {
        "total": float(df[sales_col].sum()),
        "mean": float(df[sales_col].mean()),
        "median": float(df[sales_col].median()),
        "min": float(df[sales_col].min()),
        "max": float(df[sales_col].max()),
    }

    by_month = (
        df.groupby("__month", as_index=False)[sales_col]
        .sum()
        .rename(columns={sales_col: "sales"})
        .sort_values("__month")
        .to_dict(orient="records")
    )

    metrics: Dict[str, Any] = {
        "generated_at": _now_iso(),
        "source": source_name,
        "row_count": row_count,
        "date_range": {
            "min": date_min.date().isoformat(),
            "max": date_max.date().isoformat(),
        },
        "sales": {
            "overall": overall_sales,
            "by_month": by_month,
        },
    }

    def group_sum(dim_col: str, dim_name: str) -> List[Dict[str, Any]]:
        out = (
            df.groupby(dim_col, as_index=False)[sales_col]
            .sum()
            .rename(columns={dim_col: dim_name, sales_col: "sales"})
            .sort_values("sales", ascending=False)
            .to_dict(orient="records")
        )
        return out

    if region_col:
        metrics["sales"]["by_region"] = group_sum(region_col, "region")
    if product_col:
        metrics["sales"]["by_product"] = group_sum(product_col, "product")

    # Satisfaction metrics
    if sat_col:
        df[sat_col] = pd.to_numeric(df[sat_col], errors="coerce")
        sat_df = df.dropna(subset=[sat_col])

        metrics["satisfaction"] = {
            "overall": {
                "mean": float(sat_df[sat_col].mean()) if len(sat_df) else None,
                "median": float(sat_df[sat_col].median()) if len(sat_df) else None,
                "count": int(len(sat_df)),
            },
            "by_month": (
                sat_df.groupby("__month", as_index=False)[sat_col]
                .mean()
                .rename(columns={sat_col: "avg_satisfaction"})
                .sort_values("__month")
                .to_dict(orient="records")
            ),
        }

        sat_df = sat_df.copy()
        sat_df["__year"] = sat_df[date_col].dt.year
        metrics["satisfaction"]["by_year"] = (
            sat_df.groupby("__year", as_index=False)[sat_col]
            .mean()
            .rename(columns={"__year": "year", sat_col: "avg_satisfaction"})
            .sort_values("year")
            .to_dict(orient="records")
        )

        if region_col:
            metrics["satisfaction"]["by_region"] = (
                sat_df.groupby(region_col, as_index=False)[sat_col]
                .mean()
                .rename(columns={region_col: "region", sat_col: "avg_satisfaction"})
                .sort_values("avg_satisfaction", ascending=False)
                .to_dict(orient="records")
            )

    # Demographics
    if age_col:
        df[age_col] = pd.to_numeric(df[age_col], errors="coerce")
        age_df = df.dropna(subset=[age_col])
        metrics["demographics"] = metrics.get("demographics", {})
        metrics["demographics"]["age"] = {
            "mean": float(age_df[age_col].mean()) if len(age_df) else None,
            "median": float(age_df[age_col].median()) if len(age_df) else None,
            "min": float(age_df[age_col].min()) if len(age_df) else None,
            "max": float(age_df[age_col].max()) if len(age_df) else None,
            "count": int(len(age_df)),
        }

    if gender_col:
        gender_counts = (
            df[gender_col].dropna().astype(str).value_counts(dropna=False).to_dict()
        )
        total = sum(gender_counts.values()) or 1
        gender_dist = [
            {"gender": g, "count": int(n), "percent": (n / total) * 100.0}
            for g, n in gender_counts.items()
        ]
        gender_dist.sort(key=lambda r: r["count"], reverse=True)

        metrics["demographics"] = metrics.get("demographics", {})
        metrics["demographics"]["gender"] = {"distribution": gender_dist}

    # ---- Docs (docs.jsonl): small “facts” for retrieval ----
    docs: List[Dict[str, Any]] = []

    def add_doc(doc_id: str, text: str, metadata: Dict[str, Any]) -> None:
        docs.append(
            {
                "id": doc_id,
                "text": text.strip(),
                "metadata": metadata,
                "source": source_name,
                "created_at": metrics["generated_at"],
            }
        )

    # Overall sales facts
    add_doc(
        "sales__overall__total",
        f"Total sales across all data is {_money(overall_sales['total'])}.",
        {"type": "sales_overall", "metric": "total"},
    )
    add_doc(
        "sales__overall__mean",
        f"Average sales per record is {_money(overall_sales['mean'])}.",
        {"type": "sales_overall", "metric": "mean"},
    )
    add_doc(
        "sales__overall__median",
        f"Median sale value is {_money(overall_sales['median'])}.",
        {"type": "sales_overall", "metric": "median"},
    )
    add_doc(
        "sales__overall__std",
        f"Standard deviation of sales is {_money(float(df[sales_col].std()))}.",
        {"type": "sales_overall", "metric": "std"},
    )
    add_doc(
        "sales__overall__min",
        f"Minimum sale value is {_money(overall_sales['min'])}.",
        {"type": "sales_overall", "metric": "min"},
    )
    add_doc(
        "sales__overall__max",
        f"Maximum sale value is {_money(overall_sales['max'])}.",
        {"type": "sales_overall", "metric": "max"},
    )

    # Sales by month
    for row in by_month:
        month = row["__month"]
        sales = row["sales"]
        add_doc(
            f"sales__by_month__{month}",
            f"In {month}, total sales were {_money(sales)}.",
            {"type": "sales_by_month", "month": month, "sales": float(sales)},
        )

    # Sales by region / product
    if region_col and "by_region" in metrics["sales"]:
        for r in metrics["sales"]["by_region"][:200]:
            region = r["region"]
            sales = r["sales"]
            add_doc(
                f"sales__by_region__{str(region).lower().replace(' ', '_')}",
                f"Total sales in the {region} region were {_money(sales)}.",
                {"type": "sales_by_region", "region": region, "sales": float(sales)},
            )

    if product_col and "by_product" in metrics["sales"]:
        for r in metrics["sales"]["by_product"][:200]:
            product = r["product"]
            sales = r["sales"]
            add_doc(
                f"sales__by_product__{str(product).lower().replace(' ', '_')}",
                f"Total sales for product '{product}' were {_money(sales)}.",
                {"type": "sales_by_product", "product": product, "sales": float(sales)},
            )

    # Satisfaction docs
    if (
        "satisfaction" in metrics
        and metrics["satisfaction"]["overall"]["mean"] is not None
    ):
        add_doc(
            "satisfaction__overall__mean",
            f"Average customer satisfaction is {metrics['satisfaction']['overall']['mean']:.2f}.",
            {"type": "satisfaction_overall", "metric": "mean"},
        )

        if "by_month" in metrics["satisfaction"]:
            for r in metrics["satisfaction"]["by_month"]:
                month = r.get("__month")
                avg_satisfaction = r.get("avg_satisfaction")
                if month is None or avg_satisfaction is None:
                    continue
                add_doc(
                    f"satisfaction__by_month__{month}",
                    f"In {month}, average customer satisfaction was {float(avg_satisfaction):.2f}.",
                    {
                        "type": "satisfaction_by_month",
                        "month": month,
                        "avg_satisfaction": float(avg_satisfaction),
                    },
                )

        if "by_year" in metrics["satisfaction"]:
            for r in metrics["satisfaction"]["by_year"]:
                year = r.get("year")
                avg_satisfaction = r.get("avg_satisfaction")
                if year is None or avg_satisfaction is None:
                    continue
                add_doc(
                    f"satisfaction__by_year__{year}",
                    f"In {year}, average customer satisfaction was {float(avg_satisfaction):.2f}.",
                    {
                        "type": "satisfaction_by_year",
                        "year": int(year),
                        "avg_satisfaction": float(avg_satisfaction),
                    },
                )

        if "by_region" in metrics["satisfaction"]:
            for r in metrics["satisfaction"]["by_region"][:200]:
                add_doc(
                    f"satisfaction__by_region__{str(r['region']).lower().replace(' ', '_')}",
                    f"Average customer satisfaction in {r['region']} is {r['avg_satisfaction']:.2f}.",
                    {
                        "type": "satisfaction_by_region",
                        "region": r["region"],
                        "avg_satisfaction": float(r["avg_satisfaction"]),
                    },
                )

    # Gender distribution docs
    if "demographics" in metrics and "gender" in metrics["demographics"]:
        for r in metrics["demographics"]["gender"]["distribution"][:50]:
            add_doc(
                f"gender__dist__{str(r['gender']).lower().replace(' ', '_')}",
                f"{_pct(r['percent'])} of customers are labeled gender '{r['gender']}'.",
                {
                    "type": "gender_distribution",
                    "gender": r["gender"],
                    "percent": float(r["percent"]),
                },
            )

    # Age-group sales breakdown docs
    if age_col:
        age_df_valid = df.dropna(subset=[age_col])
        if len(age_df_valid):
            bins = [0, 25, 35, 45, 55, 65, 100]
            labels = ["18-25", "26-35", "36-45", "46-55", "56-65", "65+"]
            age_df_valid = age_df_valid.copy()
            age_df_valid["__age_group"] = pd.cut(
                age_df_valid[age_col],
                bins=bins,
                labels=labels,
                right=True,
            )
            age_sales = (
                age_df_valid.groupby("__age_group", observed=False)[sales_col]
                .agg(["sum", "mean", "count"])
                .reset_index()
                .rename(
                    columns={
                        "__age_group": "age_group",
                        "sum": "total_sales",
                        "mean": "avg_sale",
                        "count": "txn_count",
                    }
                )
                .sort_values("total_sales", ascending=False)
            )
            for _, r in age_sales.iterrows():
                add_doc(
                    f"age_group__sales__{str(r['age_group']).replace('+', 'plus')}",
                    f"Customers aged {r['age_group']} generated {_money(r['total_sales'])} in total sales across {int(r['txn_count'])} transactions (avg {_money(r['avg_sale'])} per sale).",
                    {
                        "type": "age_group_sales",
                        "age_group": str(r["age_group"]),
                        "total_sales": float(r["total_sales"]),
                        "avg_sale": float(r["avg_sale"]),
                        "txn_count": int(r["txn_count"]),
                    },
                )

    return metrics, docs


def main() -> None:
    """Entry point: parse CLI arguments, run the build, and write output files."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to CSV dataset")
    parser.add_argument("--outdir", default="artifacts", help="Output directory")
    args = parser.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()

    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    df = pd.read_csv(in_path)
    metrics, docs = build_metrics_and_docs(df=df, source_name=in_path.name)

    metrics_path = outdir / "metrics.json"
    docs_path = outdir / "docs.jsonl"

    _write_json(metrics_path, metrics)
    _write_jsonl(docs_path, docs)

    print(f"Wrote {metrics_path} ({metrics_path.stat().st_size} bytes)")
    print(f"Wrote {docs_path} ({len(docs)} docs)")

    # Quick peek
    print("\nFirst 3 docs:")
    for d in docs[:3]:
        print("-", d["id"], "=>", d["text"])


if __name__ == "__main__":
    main()
