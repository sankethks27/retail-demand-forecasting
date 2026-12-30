from pathlib import Path
import json

import pandas as pd
import streamlit as st

from src.predict import forecast_saved

ROOT = Path(__file__).resolve().parent
METRICS_PATH = ROOT / "reports" / "model_metrics.json"
PRODUCTS_PATH = ROOT / "data" / "processed" / "selected_products.csv"

st.set_page_config(
    page_title="Retail Demand Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_products():
    products = pd.read_csv(
        PRODUCTS_PATH,
        dtype={"stock_code": str}
    )
    return products


@st.cache_data
def generate_forecast(scope, days, stock_code):
    return forecast_saved(
        scope=scope,
        days=days,
        stock_code=stock_code
    )


metrics = load_metrics()
products = load_products()

st.title("📈 Retail Demand Forecasting")
st.caption(
    "End-to-End Data Science Portfolio | "
    "Python • Time Series • Machine Learning"
)

st.warning(
    "Historical research demonstration: the underlying retail "
    "data ends on 8 December 2011. Forecasts cover historical "
    "dates from 9 December 2011 onward. These are NOT current "
    "2026 sales forecasts or inventory recommendations."
)

# Sidebar
st.sidebar.title("Forecast Controls")

scope_label = st.sidebar.radio(
    "Forecast type",
    [
        "Aggregate Retail Sales",
        "Individual Product (SKU)"
    ]
)

scope = (
    "aggregate"
    if scope_label == "Aggregate Retail Sales"
    else "sku"
)

days = st.sidebar.slider(
    "Forecast horizon (days)",
    min_value=1,
    max_value=28,
    value=28
)

stock_code = None

if scope == "sku":
    products = products.sort_values("rank")

    options = products["stock_code"].tolist()

    selected_sku = st.sidebar.selectbox(
        "Select product",
        options=options,
        format_func=lambda code: (
            f"{code} — "
            f"{products.loc[products.stock_code.eq(code), 'product_name'].iloc[0]}"
        )
    )

    stock_code = selected_sku

st.sidebar.divider()

st.sidebar.caption(
    "Models are loaded from verified existing project artifacts. "
    "No retraining takes place during dashboard use."
)

# Project information
st.header("Project Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Source Transactions", "1.067 million")
c2.metric("Retained Sales Lines", "933,583")
c3.metric("Selected Products", "20")
c4.metric("Historical Calendar", "738 days")

# Model information
st.header("Model Performance")

aggregate = metrics["scopes"]["aggregate"]
sku_metrics = metrics["scopes"]["sku"]

performance = (
    aggregate
    if scope == "aggregate"
    else sku_metrics
)

model = performance["selected_model"]
test = performance["test_selected"]
baseline = performance["test_baseline"]

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Selected Model",
    "Random Forest" if scope == "aggregate" else "ETS"
)

m2.metric(
    "Test WAPE",
    f"{test['wape'] * 100:.2f}%"
)

m3.metric(
    "Baseline WAPE",
    f"{baseline['wape'] * 100:.2f}%"
)

m4.metric(
    "Test MAE",
    f"{test['mae']:,.2f}"
)

st.caption(
    "These are historical held-out test results, not live "
    "performance measurements. Lower WAPE indicates less "
    "forecast error."
)

# Forecast generation
st.divider()
st.header("Generate Retail Sales Forecast")

try:
    with st.spinner("Loading trusted forecasting model..."):
        forecast = generate_forecast(
            scope,
            days,
            stock_code
        )

    forecast["date"] = pd.to_datetime(forecast["date"])

    forecast = forecast.sort_values("date")

    total_forecast = forecast["forecast"].sum()

    lower_total = forecast["lower_80"].sum()
    upper_total = forecast["upper_80"].sum()

    k1, k2, k3 = st.columns(3)

    k1.metric(
        "Forecast Units",
        f"{total_forecast:,.0f}"
    )

    k2.metric(
        "Sum of Daily Lower Bounds",
        f"{lower_total:,.0f}"
    )

    k3.metric(
        "Sum of Daily Upper Bounds",
        f"{upper_total:,.0f}"
    )

    st.caption(
        "The lower and upper figures are sums of marginal daily "
        "interval bounds, not a joint 80% interval for total sales."
    )

    # Forecast visualization
    st.subheader("Forecast Visualization")

    chart_data = forecast.set_index("date")[
        ["forecast", "lower_80", "upper_80"]
    ]

    st.line_chart(
        chart_data,
        x_label="Forecast Date",
        y_label="Observed Sales Units",
        height=400
    )

    # Forecast table
    st.subheader("Forecast Details")

    display = forecast[
        [
            "date",
            "stock_code",
            "product_name",
            "forecast",
            "lower_80",
            "upper_80"
        ]
    ].copy()

    display.columns = [
        "Date",
        "SKU",
        "Product",
        "Forecast Units",
        "Lower 80% Bound",
        "Upper 80% Bound"
    ]

    st.dataframe(
        display.round(2),
        use_container_width=True,
        hide_index=True
    )

    # Download
    csv = forecast.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Forecast CSV",
        data=csv,
        file_name="retail_demand_forecast.csv",
        mime="text/csv"
    )

    # Model details
    st.divider()

    with st.expander("Model Information"):
        st.write("Selected forecasting model:", model)

        st.write(
            "Forecast origin:",
            str(forecast["origin"].iloc[0])
        )

        st.write(
            "Last observed date:",
            "8 December 2011"
        )

        st.write(
            "Forecast period:",
            f"{forecast['date'].min().date()} "
            f"to {forecast['date'].max().date()}"
        )

        st.write(
            "Forecast horizon:",
            f"{days} days"
        )

        st.write(
            "Historical test WAPE:",
            f"{test['wape'] * 100:.2f}%"
        )

        st.write(
            "Historical test interval coverage:",
            f"{performance['validation_residual_80_interval_test_coverage'] * 100:.2f}%"
        )

except Exception as error:
    st.error(
        "Unable to generate the forecast. "
        "Check the model artifacts, dependencies and application logs."
    )

    with st.expander("Technical error details"):
        st.exception(error)

# Footer
st.divider()

st.markdown(
    """
    **Developed by Sanketh KS**

    Data Science Portfolio | Project 13 of 25

    [GitHub Repository](https://github.com/sankethks27/retail-demand-forecasting)

    Dataset: UCI Online Retail II

    Forecasts represent historical observed sales, not
    current unconstrained demand.
    """
)
