from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from utils.config import (
    CATEGORY_COLUMN,
    DATE_COLUMN,
    OPTIONAL_COLUMNS,
    PRODUCT_COLUMN,
    REGION_COLUMN,
    REQUIRED_COLUMNS,
    REVENUE_COLUMN,
    TARGET_COLUMN,
)
from utils.column_mapper import map_business_columns
from utils.data_processing import (
    aggregate_daily_sales,
    clean_sales_data,
    cleaning_summary,
    missing_values_report,
)
from utils.dataset_loader import load_dataset
from utils.feature_engineering import create_time_features
from utils.forecasting import generate_future_forecast
from utils.insights import generate_business_insights, insights_to_report
from utils.model_training import random_forest_feature_importance, train_forecasting_models
from utils.validators import validate_business_schema, validation_results_table
from utils.visualizations import (
    actual_vs_predicted_chart,
    category_sales_chart,
    correlation_heatmap,
    error_analysis_chart,
    feature_importance_chart,
    forecast_chart,
    model_accuracy_comparison_chart,
    monthly_sales_chart,
    product_sales_chart,
    region_sales_chart,
    residual_error_plot,
    revenue_distribution_chart,
    sales_trend_chart,
    seasonal_sales_chart,
    top_selling_products_chart,
)


BASE_DIR = Path(__file__).parent
SAMPLE_DATA_PATH = BASE_DIR / "dataset" / "sample_sales_data.csv"
BANNER_PATH = BASE_DIR / "assets" / "business_analytics_banner.svg"


st.set_page_config(
    page_title="AI-Based Sales & Demand Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply a clean executive dashboard look."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1260px;
        }
        h1, h2, h3 { letter-spacing: 0; }
        .metric-card {
            min-height: 116px;
            border-radius: 8px;
            border: 1px solid rgba(148, 163, 184, .30);
            border-left: 4px solid #2563eb;
            padding: 1rem;
            background: linear-gradient(180deg, #ffffff, #f8fafc);
            box-shadow: 0 10px 28px rgba(15, 23, 42, .06);
        }
        .metric-label {
            color: #64748b;
            font-size: .84rem;
            font-weight: 700;
            margin-bottom: .25rem;
        }
        .metric-value {
            color: #0f172a;
            font-size: 1.45rem;
            font-weight: 800;
            line-height: 1.2;
        }
        .metric-help {
            color: #64748b;
            font-size: .82rem;
            margin-top: .45rem;
        }
        .insight-card {
            min-height: 172px;
            border-radius: 8px;
            border: 1px solid rgba(148, 163, 184, .30);
            padding: 1rem;
            background: #ffffff;
            box-shadow: 0 8px 22px rgba(15, 23, 42, .05);
        }
        .insight-title {
            color: #475569;
            font-weight: 800;
            font-size: .9rem;
        }
        .insight-value {
            color: #111827;
            font-size: 1.32rem;
            font-weight: 850;
            margin: .35rem 0;
        }
        .workflow-box {
            border-radius: 8px;
            border: 1px solid #bfdbfe;
            background: #eff6ff;
            color: #1e3a8a;
            padding: 1rem;
            font-weight: 650;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, .24);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_state() -> None:
    defaults = {
        "original_df": None,
        "raw_df": None,
        "detected_encoding": None,
        "column_mapping": {},
        "mapping_messages": [],
        "validation_result": None,
        "cleaned_df": None,
        "engineered_df": None,
        "daily_engineered_df": None,
        "cleaning_summary_df": None,
        "training_result": None,
        "forecast_df": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


@st.cache_data(show_spinner=False)
def load_sample_dataset() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_DATA_PATH)


def reset_downstream_state() -> None:
    """Clear derived outputs when a new dataset is uploaded."""
    for key in ["cleaned_df", "engineered_df", "daily_engineered_df", "cleaning_summary_df", "training_result", "forecast_df"]:
        st.session_state[key] = None


def store_loaded_dataset(dataframe: pd.DataFrame, encoding: str, messages: list[str]) -> None:
    """Map and validate an uploaded dataframe, then store it for the app workflow."""
    mapped_df, mapping, mapping_messages = map_business_columns(dataframe)
    validation = validate_business_schema(mapped_df)

    st.session_state.original_df = dataframe
    st.session_state.raw_df = mapped_df
    st.session_state.detected_encoding = encoding
    st.session_state.column_mapping = mapping
    st.session_state.mapping_messages = messages + mapping_messages
    st.session_state.validation_result = validation
    reset_downstream_state()


@st.cache_data(show_spinner=False)
def cached_clean_data(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    return clean_sales_data(dataframe)


@st.cache_data(show_spinner=False)
def cached_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    return create_time_features(dataframe)


@st.cache_data(show_spinner=False)
def dataframe_to_csv(dataframe: pd.DataFrame) -> bytes:
    return dataframe.to_csv(index=False).encode("utf-8")


def text_to_download(text: str) -> bytes:
    return text.encode("utf-8")


def metric_card(label: str, value: str, help_text: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f"## {title}")
    st.caption(subtitle)


def ensure_dataset() -> bool:
    if st.session_state.raw_df is None:
        st.warning("Please upload a CSV file or load the sample dataset first.")
        return False
    return True


def ensure_cleaned() -> bool:
    if st.session_state.cleaned_df is None:
        st.warning("Please complete Data Cleaning before continuing.")
        return False
    return True


def ensure_features() -> bool:
    if st.session_state.engineered_df is None or st.session_state.daily_engineered_df is None:
        st.warning("Please complete Time-Based Feature Engineering before continuing.")
        return False
    return True


def ensure_model() -> bool:
    if st.session_state.training_result is None:
        st.warning("Please train the forecasting models first.")
        return False
    return True


def sidebar_navigation() -> str:
    st.sidebar.title("📊 Forecasting Menu")
    st.sidebar.caption("AI-Based Sales & Demand Forecasting")
    return st.sidebar.radio(
        "Navigation",
        [
            "🏠 Home",
            "📂 Upload Dataset",
            "🧹 Data Cleaning",
            "⚙ Feature Engineering",
            "📊 Trend & Seasonality Analysis",
            "🤖 Model Training",
            "📉 Model Evaluation",
            "📈 Forecast Prediction",
            "🧠 Business Insights",
            "⬇ Download Reports",
        ],
    )


def home_page() -> None:
    st.title("AI-Based Sales & Demand Forecasting Dashboard")
    st.markdown(
        """
        This system helps businesses forecast future sales and make better operational decisions using Machine Learning.
        It supports inventory planning, cash flow management, staffing preparation, overstock reduction, and business decision-making.
        """
    )
    if BANNER_PATH.exists():
        st.image(str(BANNER_PATH), use_container_width=True)

    st.markdown(
        """
        <div class="workflow-box">
        Historical Sales Data → Data Cleaning → Time-Based Feature Engineering → Trend & Seasonality Analysis →
        Forecast Model Training → Future Prediction → Business Insights → Visualization Dashboard → Download Forecast Reports
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Business Use", "Planning", "Inventory, staffing, cash flow")
    with col2:
        metric_card("Forecast Models", "2 Core", "Linear Regression and Random Forest")
    with col3:
        metric_card("Analysis", "Trend + Seasonality", "Built for non-technical stakeholders")
    with col4:
        metric_card("Reports", "CSV + TXT", "Forecast, processed data, insights")

    st.subheader("Expected Dataset Format")
    expected = pd.DataFrame({"Required Columns": REQUIRED_COLUMNS, "Purpose": ["Time axis", "Product analysis", "Forecast target", "Revenue trend", "Demand volume"]})
    st.dataframe(expected, use_container_width=True, hide_index=True)
    st.info(f"Optional business dimensions supported: {', '.join(OPTIONAL_COLUMNS)}")


def upload_dataset_page() -> None:
    page_header("📂 Upload Dataset", "Upload a CSV dataset and run validation checks before cleaning.")
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    load_sample = st.button("Load sample business dataset", type="secondary")

    if uploaded_file is not None:
        with st.spinner("Uploading CSV, detecting encoding, and mapping business columns..."):
            dataframe, encoding, loader_messages = load_dataset(uploaded_file)
            if dataframe is not None and encoding is not None:
                store_loaded_dataset(dataframe, encoding, loader_messages)
                st.success("Dataset loaded successfully.")
    elif load_sample:
        with st.spinner("Loading sample dataset and validating columns..."):
            dataframe = load_sample_dataset()
            store_loaded_dataset(dataframe, "utf-8", ["Sample dataset loaded successfully using utf-8 encoding."])
            st.success("Sample dataset loaded successfully.")

    if not ensure_dataset():
        return

    raw_df = st.session_state.raw_df
    validation = st.session_state.validation_result or validate_business_schema(raw_df)
    duplicate_rows = int(raw_df.duplicated().sum())

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Rows", f"{raw_df.shape[0]:,}", "Total records")
    with col2:
        metric_card("Columns", f"{raw_df.shape[1]:,}", "Available fields")
    with col3:
        metric_card("Duplicates", f"{duplicate_rows:,}", "Rows repeated exactly")
    with col4:
        metric_card("Encoding", st.session_state.detected_encoding or "Unknown", "Auto-detected CSV format")

    st.subheader("Dataset Validation Results")
    if validation["is_valid"]:
        st.success("Validation passed. Required logical business fields were detected.")
    else:
        st.error(f"Missing required logical fields: {', '.join(validation['missing_required'])}")
        st.warning("The dashboard needs a date field, product field, sales/revenue field, and quantity field.")

    for message in st.session_state.mapping_messages:
        st.info(message)

    for optional_column in validation["missing_optional"]:
        st.warning(f"Optional column {optional_column} not found. Related charts will be skipped automatically.")

    st.dataframe(
        validation_results_table(st.session_state.column_mapping, validation),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Original uploaded columns"):
        original_columns = st.session_state.original_df.columns if st.session_state.original_df is not None else raw_df.columns
        st.dataframe(pd.DataFrame({"Detected Columns": list(original_columns)}), use_container_width=True, hide_index=True)

    st.subheader("Dataset Preview")
    st.dataframe(raw_df.head(30), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Missing Value Summary")
        st.dataframe(missing_values_report(raw_df), use_container_width=True, hide_index=True)
    with right:
        st.subheader("Column Datatypes")
        dtype_df = pd.DataFrame({"Column": raw_df.columns, "Datatype": raw_df.dtypes.astype(str).values})
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)


def cleaning_page() -> None:
    page_header("🧹 Data Cleaning & Preprocessing", "Handle missing values, duplicates, dates, sorting, and outliers.")
    if not ensure_dataset():
        return

    validation = validate_business_schema(st.session_state.raw_df)
    if not validation["is_valid"]:
        st.error(
            "Cleaning cannot continue because these required logical fields are missing: "
            f"{', '.join(validation['missing_required'])}"
        )
        return

    with st.spinner("Cleaning dataset and preparing business-ready records..."):
        try:
            cleaned_df, summary = cached_clean_data(st.session_state.raw_df)
            st.session_state.cleaned_df = cleaned_df
            st.session_state.cleaning_summary_df = cleaning_summary(st.session_state.raw_df, cleaned_df)
        except Exception as error:
            st.error(f"Data preprocessing failed: {error}")
            return

    st.success("Data cleaning completed successfully.")
    st.subheader("Before vs After Cleaning")
    st.dataframe(st.session_state.cleaning_summary_df, use_container_width=True, hide_index=True)

    st.subheader("Data Preprocessing Summary")
    for item in summary:
        st.markdown(f"- {item}")

    st.subheader("Cleaned Dataset Preview")
    st.dataframe(st.session_state.cleaned_df.head(30), use_container_width=True)


def feature_engineering_page() -> None:
    page_header("⚙ Time-Based Feature Engineering", "Create calendar, weekday/weekend, and seasonal demand indicators.")
    if not ensure_cleaned():
        return

    try:
        engineered_df = cached_features(st.session_state.cleaned_df)
        daily_df = aggregate_daily_sales(st.session_state.cleaned_df)
        daily_engineered_df = cached_features(daily_df)
        st.session_state.engineered_df = engineered_df
        st.session_state.daily_engineered_df = daily_engineered_df
    except Exception as error:
        st.error(f"Feature engineering failed: {error}")
        return

    st.success("Created Year, Month, Day, Quarter, Week, DayOfWeek, Weekend/Weekday, Season, and SeasonCode.")
    st.info("Time features help models learn repeating patterns such as monthly cycles, weekday demand shifts, and seasonal spikes.")
    st.dataframe(st.session_state.engineered_df.head(35), use_container_width=True)


def trend_seasonality_page() -> None:
    page_header("📊 Trend & Seasonality Analysis Dashboard", "Business visualizations for sales growth, seasonal demand, products, and regions.")
    if not ensure_features():
        return

    df = st.session_state.engineered_df
    min_date, max_date = df[DATE_COLUMN].min(), df[DATE_COLUMN].max()
    monthly_sales = df.groupby(df[DATE_COLUMN].dt.to_period("M"))[TARGET_COLUMN].sum()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Total Sales", f"{df[TARGET_COLUMN].sum():,.0f}", "Historical sales volume")
    with col2:
        metric_card("Total Revenue", f"{df[REVENUE_COLUMN].sum():,.0f}", "Cash flow signal")
    with col3:
        metric_card("Best Month", str(monthly_sales.idxmax()), "Highest demand period")
    with col4:
        metric_card("Date Range", f"{min_date.date()} to {max_date.date()}", "Historical coverage")

    left, right = st.columns(2)
    with left:
        st.pyplot(sales_trend_chart(df), use_container_width=True)
        st.pyplot(seasonal_sales_chart(df), use_container_width=True)
        category_fig = category_sales_chart(df)
        if category_fig is not None:
            st.pyplot(category_fig, use_container_width=True)
        else:
            st.pyplot(product_sales_chart(df), use_container_width=True)
        st.pyplot(correlation_heatmap(df), use_container_width=True)
    with right:
        st.pyplot(monthly_sales_chart(df), use_container_width=True)
        st.pyplot(product_sales_chart(df), use_container_width=True)
        st.pyplot(revenue_distribution_chart(df), use_container_width=True)
        region_fig = region_sales_chart(df)
        if region_fig is not None:
            st.pyplot(region_fig, use_container_width=True)
        st.pyplot(top_selling_products_chart(df), use_container_width=True)

    st.info("Use these charts to identify sales growth, seasonal demand, high-performing products, and weak demand periods.")


def model_training_page() -> None:
    page_header("🤖 Forecast Model Training", "Train Linear Regression and Random Forest using an 80-20 chronological split.")
    if not ensure_features():
        return

    if st.button("Train forecast models", type="primary"):
        with st.spinner("Training forecasting models and generating predictions..."):
            try:
                st.session_state.training_result = train_forecasting_models(st.session_state.daily_engineered_df)
                st.success("Model training completed successfully.")
            except Exception as error:
                st.error(f"Model training failed: {error}")
                return

    if st.session_state.training_result is None:
        st.info("Click the training button to compare models.")
        return

    comparison = st.session_state.training_result["comparison"].copy()
    st.subheader("Model Comparison Table")
    st.dataframe(
        comparison.style.format({"MAE": "{:.2f}", "MSE": "{:.2f}", "RMSE": "{:.2f}", "R2 Score": "{:.4f}"}),
        use_container_width=True,
    )
    st.success(f"Best model selected for forecasting: {st.session_state.training_result['best_model_name']}")

    importance_df = random_forest_feature_importance(st.session_state.training_result)
    if not importance_df.empty:
        st.subheader("Feature Importance")
        st.pyplot(feature_importance_chart(importance_df), use_container_width=True)
        st.dataframe(importance_df, use_container_width=True, hide_index=True)


def model_evaluation_page() -> None:
    page_header("📉 Model Evaluation & Error Analysis", "Understand model accuracy and forecast error in business-friendly terms.")
    if not ensure_model():
        return

    result = st.session_state.training_result
    best_row = result["comparison"].iloc[0]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("MAE", f"{best_row['MAE']:,.2f}", "Average absolute sales error")
    with col2:
        metric_card("MSE", f"{best_row['MSE']:,.2f}", "Penalizes large mistakes")
    with col3:
        metric_card("RMSE", f"{best_row['RMSE']:,.2f}", "Typical forecast error size")
    with col4:
        metric_card("R² Score", f"{best_row['R2 Score']:.4f}", "Explained sales variation")

    left, right = st.columns(2)
    with left:
        st.pyplot(actual_vs_predicted_chart(result["y_test"], result["best_predictions"]), use_container_width=True)
        st.pyplot(residual_error_plot(result["y_test"], result["best_predictions"]), use_container_width=True)
    with right:
        st.pyplot(error_analysis_chart(result["y_test"], result["best_predictions"]), use_container_width=True)
        st.pyplot(model_accuracy_comparison_chart(result["comparison"]), use_container_width=True)

    st.info("Business note: lower MAE/RMSE means forecasts are closer to actual sales. Residuals centered near zero indicate balanced prediction errors.")


def forecast_prediction_page() -> None:
    page_header("📈 Future Sales Forecasting", "Forecast future sales or demand for inventory, staffing, and cash flow planning.")
    if not ensure_model() or not ensure_features():
        return

    left, right = st.columns(2)
    with left:
        frequency = st.selectbox("Forecast period type", ["Days", "Months"])
    with right:
        periods = st.number_input(f"Number of future {frequency.lower()}", min_value=1, max_value=365, value=30, step=1)

    if st.button("Generate future forecast", type="primary"):
        with st.spinner("Generating future demand forecast..."):
            try:
                last_date = st.session_state.daily_engineered_df[DATE_COLUMN].max()
                st.session_state.forecast_df = generate_future_forecast(
                    st.session_state.training_result["best_model"], last_date, int(periods), frequency
                )
                st.success("Future forecast generated successfully.")
            except Exception as error:
                st.error(f"Forecast generation failed: {error}")
                return

    if st.session_state.forecast_df is None:
        st.info("Generate a forecast to view future demand trends and download reports.")
        return

    forecast_df = st.session_state.forecast_df
    start_value = forecast_df["Predicted Sales"].iloc[0]
    end_value = forecast_df["Predicted Sales"].iloc[-1]
    growth_pct = 0 if start_value == 0 else ((end_value - start_value) / start_value) * 100
    direction = "increase" if growth_pct >= 0 else "decrease"

    col1, col2, col3 = st.columns(3)
    with col1:
        metric_card("Forecast Start", f"{start_value:,.2f}", "First forecasted period")
    with col2:
        metric_card("Forecast End", f"{end_value:,.2f}", "Last forecasted period")
    with col3:
        metric_card("Predicted Trend", f"{growth_pct:,.2f}%", f"Expected {direction} over selected horizon")

    st.pyplot(forecast_chart(forecast_df), use_container_width=True)
    st.subheader("Future Sales Forecast Table")
    st.dataframe(forecast_df, use_container_width=True, hide_index=True)
    st.download_button("Download forecast CSV", dataframe_to_csv(forecast_df), "future_sales_forecast.csv", "text/csv")


def business_insights_page() -> None:
    page_header("🧠 Business Insights Dashboard", "Automatic business recommendations for non-technical stakeholders.")
    if not ensure_cleaned():
        return

    insights = generate_business_insights(st.session_state.cleaned_df, st.session_state.forecast_df)
    columns = st.columns(3)
    for index, insight in enumerate(insights):
        with columns[index % 3]:
            st.markdown(
                f"""
                <div class="insight-card">
                    <div class="insight-title">{insight['title']}</div>
                    <div class="insight-value">{insight['value']}</div>
                    <div class="metric-help">{insight['detail']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("Business Summary Panel")
    st.write(
        "These insights can support inventory planning, staffing schedules, cash flow expectations, promotional strategy, and loss reduction."
    )


def download_reports_page() -> None:
    page_header("⬇ Download Reports", "Export forecast, processed data, and business insights for submission or presentation.")

    if st.session_state.forecast_df is not None:
        st.download_button(
            "Download forecast CSV",
            dataframe_to_csv(st.session_state.forecast_df),
            "future_sales_forecast.csv",
            "text/csv",
            type="primary",
        )
    else:
        st.info("Generate a forecast first to download the forecast CSV.")

    if st.session_state.engineered_df is not None:
        st.download_button(
            "Download processed dataset CSV",
            dataframe_to_csv(st.session_state.engineered_df),
            "processed_sales_dataset.csv",
            "text/csv",
        )
    else:
        st.info("Complete feature engineering first to download the processed dataset.")

    if st.session_state.cleaned_df is not None:
        insights = generate_business_insights(st.session_state.cleaned_df, st.session_state.forecast_df)
        report_text = insights_to_report(insights)
        st.download_button(
            "Download business insights report",
            text_to_download(report_text),
            "business_insights_report.txt",
            "text/plain",
        )
    else:
        st.info("Complete data cleaning first to download the business insights report.")


def main() -> None:
    inject_custom_css()
    initialize_state()
    selected_page = sidebar_navigation()

    pages = {
        "🏠 Home": home_page,
        "📂 Upload Dataset": upload_dataset_page,
        "🧹 Data Cleaning": cleaning_page,
        "⚙ Feature Engineering": feature_engineering_page,
        "📊 Trend & Seasonality Analysis": trend_seasonality_page,
        "🤖 Model Training": model_training_page,
        "📉 Model Evaluation": model_evaluation_page,
        "📈 Forecast Prediction": forecast_prediction_page,
        "🧠 Business Insights": business_insights_page,
        "⬇ Download Reports": download_reports_page,
    }

    try:
        pages[selected_page]()
    except Exception as error:
        st.error(f"Unexpected application error: {error}")


if __name__ == "__main__":
    main()
