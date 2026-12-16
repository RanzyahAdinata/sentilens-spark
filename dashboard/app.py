"""StockLens-Spark Interactive Dashboard (Streamlit + Plotly).

Designed for Modern Supermarket & Multi-Region Fresh Retail Decision Makers.
Run with: streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import AVG_UNIT_MARGIN_IDR, AVG_UNIT_WASTE_COST_IDR, METRICS_DIR, SPARK_ANALYTICS_DIR

st.set_page_config(
    page_title="StockLens-Spark | Fresh Retail Demand Intelligence",
    page_icon="🥬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _analytics_path(filename: str) -> Path:
    """Resolve analytics CSV from processed Spark output or committed repo metrics."""
    p1 = SPARK_ANALYTICS_DIR / filename
    if p1.exists():
        return p1
    return METRICS_DIR / "analytics" / filename


@st.cache_data
def load_dashboard_data() -> dict:
    with open(METRICS_DIR / "dataset_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    with open(METRICS_DIR / "model_comparison.json", "r", encoding="utf-8") as f:
        model_json = json.load(f)

    return {
        "audit": audit,
        "model_json": model_json,
        "daily": pd.read_csv(_analytics_path("daily_trend.csv"), parse_dates=["dt"]),
        "hourly": pd.read_csv(_analytics_path("hourly_profile.csv")),
        "city": pd.read_csv(_analytics_path("city_summary.csv")),
        "category": pd.read_csv(_analytics_path("category_summary.csv")),
        "stockout_sev": pd.read_csv(_analytics_path("stockout_severity.csv")),
        "weather_promo": pd.read_csv(_analytics_path("weather_promo_impact.csv")),
        "model_comp": pd.read_csv(METRICS_DIR / "model_comparison.csv"),
        "business_impact": pd.read_csv(METRICS_DIR / "business_impact.csv"),
        "feature_imp": pd.read_csv(METRICS_DIR / "feature_importance.csv"),
        "dl_hist": pd.read_csv(METRICS_DIR / "pytorch_training_history.csv"),
        "city_fc": pd.read_csv(METRICS_DIR / "eval_city_daily_forecasts.csv", parse_dates=["dt"]),
    }


def main() -> None:
    try:
        data = load_dashboard_data()
    except FileNotFoundError as exc:
        st.error(
            f"Pipeline artifacts not found ({exc}). Please run `python scripts/run_all.py` first."
        )
        st.stop()

    audit = data["audit"]
    comp = data["model_comp"]
    best_row = comp.sort_values("latent_wape_pct").iloc[0]
    naive_row = comp[comp["model"].str.contains("Naive")].iloc[0]

    # Sidebar
    st.sidebar.title("🥬 StockLens-Spark")
    st.sidebar.caption("Stockout-Aware Fresh Retail Demand Forecasting for Modern Supermarkets")
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Dataset:** `{audit['dataset']}`")
    st.sidebar.markdown(f"**Scale:** `{audit['total_rows']:,}` records")
    st.sidebar.markdown(f"**Coverage:** `{audit['n_cities']}` cities · `{audit['n_stores']}` stores · `{audit['n_products']}` SKUs")
    st.sidebar.markdown(f"**Date Range:** `{audit['date_range']}`")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Supermarket Unit Economics Simulator**")
    unit_margin = st.sidebar.slider(
        "Avg Fresh Unit Margin (Rp)", min_value=2000, max_value=20000, value=int(AVG_UNIT_MARGIN_IDR), step=500
    )
    unit_waste = st.sidebar.slider(
        "Avg Perishable Waste Cost (Rp)", min_value=3000, max_value=30000, value=int(AVG_UNIT_WASTE_COST_IDR), step=500
    )

    # Header
    st.title("StockLens-Spark: Multi-Region Supermarket Demand Intelligence")
    st.markdown(
        "End-to-end **Apache Spark (PySpark)** Big Data pipeline & **Stockout-Aware Hybrid AI** "
        "(Spark MLlib + LightGBM + XGBoost + PyTorch Deep Learning) for perishable fresh produce replenishment."
    )

    # Top KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Big Data Scale", f"{audit['total_rows'] / 1e6:.2f}M Rows", f"{audit['n_time_series']:,} Time Series")
    c2.metric("Multi-Region Footprint", f"{audit['n_cities']} Cities", f"{audit['n_stores']} Stores · {audit['n_products']} SKUs")
    c3.metric("Daily Stockout Rate", f"{audit['stockout_day_rate_pct']:.1f}%", f"{audit['avg_stockout_hours_per_day']:.2f} hrs/day OOS", delta_color="inverse")
    c4.metric(
        "Best AI WAPE",
        f"{best_row['latent_wape_pct']:.2f}%",
        f"{best_row['latent_wape_pct'] - naive_row['latent_wape_pct']:.2f}% vs Naive",
        delta_color="inverse",
    )
    c5.metric("Best Forecast R²", f"{best_row['latent_r2']:.4f}", f"Bias: {best_row['latent_bias_pct']:+.2f}%")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Big Data Overview",
        "🏙️ Multi-City & Stockout Lens",
        "🌦️ Weather & Promo Lift",
        "🤖 AI Model Benchmark",
        "💰 Supermarket ROI Simulator",
    ])

    # ---------------- TAB 1: OVERVIEW ----------------
    with tab1:
        st.subheader("Daily Observed Sales vs. Stockout-Recovered Latent Demand (97 Days)")
        daily = data["daily"]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(
                x=daily["dt"], y=daily["total_recovered_demand"],
                name="Recovered Latent Demand", line=dict(color="#1B4F72", width=2.5),
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=daily["dt"], y=daily["total_observed_sales"],
                name="Observed Sales (Censored)", line=dict(color="#16A085", width=2, dash="dash"),
                fill="tonexty", fillcolor="rgba(230, 126, 34, 0.22)",
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Bar(
                x=daily["dt"], y=daily["stockout_day_rate_pct"],
                name="Stockout Rate (%)", marker_color="rgba(192, 57, 43, 0.35)",
            ),
            secondary_y=True,
        )
        fig.update_yaxes(title_text="Total Daily Units", secondary_y=False)
        fig.update_yaxes(title_text="Daily Stockout Rate (%)", secondary_y=True, range=[0, 80])
        fig.update_layout(height=470, hovermode="x unified", legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Intraday Supermarket Demand vs. Stockout Escalation")
            hourly = data["hourly"]
            fig_h = make_subplots(specs=[[{"secondary_y": True}]])
            fig_h.add_trace(
                go.Bar(x=hourly["hour"], y=hourly["demand_share_pct"], name="Demand Share (%)", marker_color="#1B4F72"),
                secondary_y=False,
            )
            fig_h.add_trace(
                go.Scatter(x=hourly["hour"], y=hourly["stockout_rate_pct"], name="OOS Probability (%)", mode="lines+markers", line=dict(color="#C0392B", width=2.5)),
                secondary_y=True,
            )
            fig_h.update_xaxes(title_text="Hour of Day (00–23)")
            fig_h.update_yaxes(title_text="Demand Share (%)", secondary_y=False)
            fig_h.update_yaxes(title_text="Hourly Stockout Rate (%)", secondary_y=True)
            fig_h.update_layout(height=380, legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig_h, use_container_width=True)

        with col_b:
            st.subheader("Censoring Severity by Out-of-Stock Duration")
            sev = data["stockout_sev"]
            fig_s = go.Figure()
            fig_s.add_trace(go.Bar(x=sev["stockout_bucket"], y=sev["avg_observed_sales"], name="Observed Sales", marker_color="#16A085"))
            fig_s.add_trace(go.Bar(x=sev["stockout_bucket"], y=sev["avg_recovered_demand"], name="Recovered Latent Demand", marker_color="#1B4F72"))
            fig_s.update_layout(barmode="group", height=380, yaxis_title="Avg Units / Store-SKU", legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig_s, use_container_width=True)

    # ---------------- TAB 2: MULTI-CITY ----------------
    with tab2:
        st.subheader("Multi-Region Demand Volume & Stockout Loss Across 18 Cities")
        city = data["city"].copy()
        city["city_label"] = city["city_id"].apply(lambda c: f"City {int(c)}")

        fig_c = go.Figure()
        fig_c.add_trace(go.Bar(x=city["city_label"], y=city["total_observed_sales"], name="Observed Sales", marker_color="#16A085"))
        fig_c.add_trace(go.Bar(x=city["city_label"], y=city["total_lost_demand"], name="Estimated Lost Demand (Stockout)", marker_color="#E67E22"))
        fig_c.update_layout(barmode="stack", height=440, yaxis_title="Total Units", legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig_c, use_container_width=True)

        st.subheader("Spark SQL Regional Summary Table")
        st.dataframe(city.drop(columns=["city_label"]), use_container_width=True, hide_index=True)

    # ---------------- TAB 3: WEATHER & PROMO ----------------
    with tab3:
        st.subheader("Fresh Produce Demand Sensitivity: Weather × Holiday × Promotion")
        wp = data["weather_promo"]
        fig_wp = px.bar(
            wp,
            x="weather_regime",
            y="avg_recovered_demand",
            color="promo_status",
            facet_col="day_type",
            barmode="group",
            color_discrete_map={"Promo Active": "#E67E22", "Regular Price": "#1B4F72"},
            labels={"avg_recovered_demand": "Avg Recovered Demand", "weather_regime": "Weather Regime"},
            height=430,
        )
        st.plotly_chart(fig_wp, use_container_width=True)

        st.subheader("Category-Level Demand & Stockout Profile")
        cat = data["category"].copy()
        cat["cat_label"] = cat["first_category_id"].apply(lambda x: f"Category {int(x)}")
        fig_cat = px.scatter(
            cat,
            x="stockout_day_rate_pct",
            y="avg_recovered_demand",
            size="total_records",
            color="lost_demand_pct",
            hover_name="cat_label",
            color_continuous_scale="YlOrRd",
            labels={
                "stockout_day_rate_pct": "Stockout Day Rate (%)",
                "avg_recovered_demand": "Avg Recovered Demand",
                "lost_demand_pct": "Lost Demand (%)",
            },
            height=400,
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    # ---------------- TAB 4: AI MODEL BENCHMARK ----------------
    with tab4:
        st.subheader("Comprehensive AI Model Evaluation (350,000 Out-of-Sample Eval Rows)")
        st.dataframe(
            comp[[
                "model", "training_target", "latent_wape_pct", "latent_rmse",
                "latent_mae", "latent_r2", "latent_bias_pct", "instock_wape_pct", "runtime_sec",
            ]],
            use_container_width=True,
            hide_index=True,
        )

        col1, col2 = st.columns(2)
        with col1:
            fig_m = px.bar(
                comp.sort_values("latent_wape_pct"),
                x="latent_wape_pct",
                y="model",
                orientation="h",
                color="latent_wape_pct",
                color_continuous_scale="Tealgrn",
                title="Model Comparison: Latent Demand WAPE % (Lower is Better)",
                labels={"latent_wape_pct": "WAPE (%)", "model": ""},
                height=380,
            )
            fig_m.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_m, use_container_width=True)

        with col2:
            fi = data["feature_imp"].head(12).iloc[::-1]
            fig_fi = px.bar(
                fi,
                x="importance_gain_pct",
                y="feature",
                orientation="h",
                title="Top 12 Predictive Features (LightGBM Gain %)",
                labels={"importance_gain_pct": "Gain Share (%)", "feature": ""},
                color_discrete_sequence=["#1B4F72"],
                height=380,
            )
            st.plotly_chart(fig_fi, use_container_width=True)

        st.subheader("Interactive 7-Day City Demand Forecast Explorer")
        fc = data["city_fc"]
        selected_city = st.selectbox("Select City to Inspect 7-Day Forecast:", sorted(fc["city_id"].unique()), format_func=lambda c: f"City {int(c)}")
        sub_fc = fc[fc["city_id"] == selected_city].sort_values("dt")

        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(x=sub_fc["dt"], y=sub_fc["recovered_demand"], mode="lines+markers", name="Actual Recovered Demand", line=dict(color="#1C2833", width=3)))
        fig_fc.add_trace(go.Scatter(x=sub_fc["dt"], y=sub_fc["pred_hybrid"], mode="lines+markers", name="StockLens Hybrid Ensemble", line=dict(color="#16A085", width=2.5)))
        fig_fc.add_trace(go.Scatter(x=sub_fc["dt"], y=sub_fc["pred_pytorch"], mode="lines+markers", name="PyTorch DeepNet", line=dict(color="#7D3C98", width=2, dash="dot")))
        fig_fc.add_trace(go.Scatter(x=sub_fc["dt"], y=sub_fc["pred_naive"], mode="lines+markers", name="Naive Raw-Sales Model", line=dict(color="#C0392B", width=2, dash="dash")))
        fig_fc.update_layout(height=400, yaxis_title="Daily Demand Units", hovermode="x unified", legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig_fc, use_container_width=True)

    # ---------------- TAB 5: BUSINESS IMPACT ----------------
    with tab5:
        st.subheader("Modern Supermarket 7-Day Inventory Economics (Live Unit Cost Simulation)")
        biz = data["business_impact"].copy()
        # Dynamically recompute Rupiah costs using sidebar sliders
        biz["waste_cost_m_idr"] = (biz["overstock_units"] * unit_waste / 1e6).round(2)
        biz["lost_margin_m_idr"] = (biz["understock_units"] * unit_margin / 1e6).round(2)
        biz["total_cost_m_idr"] = (biz["waste_cost_m_idr"] + biz["lost_margin_m_idr"]).round(2)
        biz = biz.sort_values("total_cost_m_idr")

        best_biz = biz.iloc[0]
        naive_biz = biz[biz["model"].str.contains("Naive")].iloc[0]
        weekly_saving = naive_biz["total_cost_m_idr"] - best_biz["total_cost_m_idr"]
        annual_saving = weekly_saving * 52.0

        k1, k2, k3 = st.columns(3)
        k1.metric("7-Day Cost Savings vs. Naive", f"Rp {weekly_saving:,.1f} Juta", f"{best_biz['model']}")
        k2.metric("Projected Annualized Savings", f"Rp {annual_saving / 1000:,.2f} Miliar", "Across 898 Stores / 18 Cities")
        k3.metric("Shelf Fill Rate Improvement", f"{best_biz['fill_rate_pct']:.2f}%", f"+{best_biz['fill_rate_pct'] - naive_biz['fill_rate_pct']:.2f}% vs Naive")

        fig_b = go.Figure()
        fig_b.add_trace(go.Bar(y=biz["model"], x=biz["waste_cost_m_idr"], name="Overstock / Food Waste Cost (M IDR)", orientation="h", marker_color="#E67E22"))
        fig_b.add_trace(go.Bar(y=biz["model"], x=biz["lost_margin_m_idr"], name="Understock / Lost Margin (M IDR)", orientation="h", marker_color="#C0392B"))
        fig_b.update_layout(barmode="stack", height=420, xaxis_title="7-Day Total Mismatch Cost (Million IDR)", legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig_b, use_container_width=True)

        st.dataframe(
            biz[["model", "overstock_units", "understock_units", "waste_cost_m_idr", "lost_margin_m_idr", "total_cost_m_idr", "fill_rate_pct"]],
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
