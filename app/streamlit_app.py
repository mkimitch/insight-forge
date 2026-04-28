"""InsightForge — Streamlit UI with chat + visualizations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Ensure the src directory is on the Python path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from insightforge.chain import ask, build_chain
from insightforge.config import ARTIFACTS_DIR, METRICS_PATH
from insightforge.data import load_sales_data
from insightforge.metrics import (
    customer_segments,
    sales_by_period,
    sales_by_product,
    sales_by_region,
    satisfaction_summary,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="InsightForge", page_icon="📊", layout="wide")
st.title("📊 InsightForge")
st.caption("AI-Powered Business Intelligence Assistant")


# ── Cached loaders ───────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading sales data…")
def _load_data() -> pd.DataFrame:
    return load_sales_data()


@st.cache_resource(show_spinner="Building RAG chain…")
def _build_chain():
    return build_chain()


@st.cache_data(show_spinner="Loading metrics…")
def _load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


df = _load_data()
chain, retriever = _build_chain()
metrics = _load_metrics()

# ── Sidebar: data overview ───────────────────────────────────────────────────
with st.sidebar:
    st.header("Dataset Overview")
    st.metric("Total Rows", f"{len(df):,}")
    st.metric("Date Range", f"{df['Date'].min().date()} → {df['Date'].max().date()}")
    st.metric(
        "Total Sales",
        f"${metrics['sales']['overall']['total']:,.0f}",
    )
    st.metric(
        "Avg Sale",
        f"${metrics['sales']['overall']['mean']:,.2f}",
    )
    st.divider()
    st.subheader("Navigation")
    page = st.radio(
        "Go to",
        ["💬 Chat", "📈 Visualizations", "🧪 Evaluation"],
        label_visibility="collapsed",
    )

# ── Page: Chat ───────────────────────────────────────────────────────────────
if page == "💬 Chat":
    st.header("Chat with InsightForge")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"].replace("$", "\\$"))

    prompt = st.chat_input("Ask about sales trends, regions, products, or customers…")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                answer = ask(
                    chain,
                    question=prompt,
                    chat_history=st.session_state.messages[:-1],
                )
            st.markdown(answer.replace("$", "\\$"))

        st.session_state.messages.append({"role": "assistant", "content": answer})

# ── Page: Visualizations ─────────────────────────────────────────────────────
elif page == "📈 Visualizations":
    st.header("Data Visualizations")

    tab_time, tab_product, tab_region, tab_demo = st.tabs(
        [
            "Sales Trends",
            "Product Performance",
            "Regional Analysis",
            "Demographics",
        ]
    )

    # --- Sales trends over time ---
    with tab_time:
        monthly = sales_by_period(df, freq="M")
        fig_trend = px.line(
            monthly,
            x="period",
            y="total_sales",
            title="Monthly Sales Trend",
            labels={"period": "Month", "total_sales": "Total Sales ($)"},
        )
        fig_trend.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_trend, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Monthly Statistics")
            st.dataframe(
                monthly[["period", "total_sales", "avg_sale", "median", "std"]].rename(
                    columns={
                        "period": "Month",
                        "total_sales": "Total",
                        "avg_sale": "Mean",
                        "median": "Median",
                        "std": "Std Dev",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        with col2:
            fig_bar = px.bar(
                monthly,
                x="period",
                y="total_sales",
                title="Monthly Sales (Bar)",
                labels={"period": "Month", "total_sales": "Total Sales ($)"},
            )
            fig_bar.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig_bar, use_container_width=True)

    # --- Product performance ---
    with tab_product:
        products = sales_by_product(df, top_n=10)
        fig_prod = px.bar(
            products,
            x="Product",
            y="total_sales",
            title="Top Products by Sales",
            labels={"total_sales": "Total Sales ($)"},
            color="Product",
        )
        st.plotly_chart(fig_prod, use_container_width=True)

        st.subheader("Product Statistics")
        st.dataframe(
            products.rename(
                columns={
                    "total_sales": "Total Sales",
                    "avg_sale": "Mean Sale",
                    "median_sale": "Median",
                    "std_sale": "Std Dev",
                    "txn_count": "Transactions",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    # --- Regional analysis ---
    with tab_region:
        regions = sales_by_region(df)
        fig_region = px.pie(
            regions,
            values="total_sales",
            names="Region",
            title="Sales Distribution by Region",
        )
        st.plotly_chart(fig_region, use_container_width=True)

        fig_region_bar = px.bar(
            regions,
            x="Region",
            y="total_sales",
            title="Regional Sales Comparison",
            labels={"total_sales": "Total Sales ($)"},
            color="Region",
        )
        st.plotly_chart(fig_region_bar, use_container_width=True)

        st.subheader("Regional Statistics")
        st.dataframe(
            regions.rename(
                columns={
                    "total_sales": "Total Sales",
                    "avg_sale": "Mean Sale",
                    "median_sale": "Median",
                    "std_sale": "Std Dev",
                    "txn_count": "Transactions",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    # --- Demographics ---
    with tab_demo:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Age Distribution")
            fig_age = px.histogram(
                df,
                x="Customer_Age",
                nbins=20,
                title="Customer Age Distribution",
                labels={"Customer_Age": "Age"},
            )
            st.plotly_chart(fig_age, use_container_width=True)

        with col2:
            st.subheader("Gender Split")
            gender_counts = df["Customer_Gender"].value_counts().reset_index()
            gender_counts.columns = ["Gender", "Count"]
            fig_gender = px.pie(
                gender_counts,
                values="Count",
                names="Gender",
                title="Customer Gender Distribution",
            )
            st.plotly_chart(fig_gender, use_container_width=True)

        st.subheader("Customer Segmentation (Age Group × Gender)")
        segments = customer_segments(df)
        segments["age_group"] = segments["age_group"].astype(str)
        fig_seg = px.bar(
            segments,
            x="age_group",
            y="total_sales",
            color="Customer_Gender",
            barmode="group",
            title="Sales by Age Group & Gender",
            labels={
                "age_group": "Age Group",
                "total_sales": "Total Sales ($)",
                "Customer_Gender": "Gender",
            },
        )
        st.plotly_chart(fig_seg, use_container_width=True)

        st.subheader("Satisfaction by Region")
        sat = satisfaction_summary(df)
        if "by_region" in sat:
            sat_df = pd.DataFrame(sat["by_region"])
            fig_sat = px.bar(
                sat_df,
                x="Region",
                y="avg_satisfaction",
                title="Average Customer Satisfaction by Region",
                labels={"avg_satisfaction": "Avg Satisfaction"},
                color="Region",
            )
            st.plotly_chart(fig_sat, use_container_width=True)

# ── Page: Evaluation ─────────────────────────────────────────────────────────
elif page == "🧪 Evaluation":
    st.header("Model Evaluation (LLM-as-Judge)")
    st.write(
        "Run the built-in evaluation set to assess the assistant's accuracy. "
        "Each answer is graded by an LLM against a reference answer (CORRECT / INCORRECT)."
    )

    eval_results_path = ARTIFACTS_DIR / "eval_results.json"

    if eval_results_path.exists():
        st.info("Previous evaluation results found. Showing cached results.")
        results = json.loads(eval_results_path.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)

    if st.button("Run Evaluation", type="primary"):
        with st.spinner("Running evaluation (this calls the LLM for each question)…"):
            from insightforge.eval import run_evaluation, save_evaluation

            results = run_evaluation(chain)
            save_evaluation(results, eval_results_path)

        st.success(f"Evaluation complete — {len(results)} questions graded.")
        st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
