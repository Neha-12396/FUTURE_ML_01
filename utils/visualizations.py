"""Reusable Matplotlib and Seaborn chart functions."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from utils.config import CATEGORY_COLUMN, DATE_COLUMN, PRODUCT_COLUMN, REGION_COLUMN, REVENUE_COLUMN, TARGET_COLUMN


def apply_chart_style() -> None:
    """Apply a consistent professional chart style."""
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["axes.edgecolor"] = "#D8DEE9"
    plt.rcParams["axes.titleweight"] = "bold"


def sales_trend_chart(dataframe: pd.DataFrame):
    apply_chart_style()
    daily_sales = dataframe.groupby(DATE_COLUMN, as_index=False)[TARGET_COLUMN].sum()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.lineplot(data=daily_sales, x=DATE_COLUMN, y=TARGET_COLUMN, ax=ax, linewidth=2.5, color="#2563EB")
    ax.set_title("Sales Trend Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    fig.tight_layout()
    return fig


def monthly_sales_chart(dataframe: pd.DataFrame):
    apply_chart_style()
    monthly = dataframe.copy()
    monthly["Month"] = monthly[DATE_COLUMN].dt.strftime("%b")
    monthly_grouped = monthly.groupby("Month", sort=False)[TARGET_COLUMN].sum().reset_index()
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=monthly_grouped, x="Month", y=TARGET_COLUMN, ax=ax, color="#14B8A6")
    ax.set_title("Monthly Sales")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")
    fig.tight_layout()
    return fig


def seasonal_sales_chart(dataframe: pd.DataFrame):
    apply_chart_style()
    seasonal = dataframe.groupby("Season", as_index=False)[TARGET_COLUMN].sum()
    order = ["Winter", "Spring", "Summer", "Monsoon", "Festive"]
    seasonal["Season"] = pd.Categorical(seasonal["Season"], categories=order, ordered=True)
    seasonal = seasonal.sort_values("Season")
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=seasonal, x="Season", y=TARGET_COLUMN, ax=ax, color="#0EA5E9")
    ax.set_title("Seasonal Sales Patterns")
    ax.set_xlabel("Season")
    ax.set_ylabel("Sales")
    fig.tight_layout()
    return fig


def product_sales_chart(dataframe: pd.DataFrame, top_n: int = 10):
    apply_chart_style()
    product_sales = (
        dataframe.groupby(PRODUCT_COLUMN)[TARGET_COLUMN].sum().sort_values(ascending=False).head(top_n).reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=product_sales, y=PRODUCT_COLUMN, x=TARGET_COLUMN, ax=ax, color="#6366F1")
    ax.set_title("Product-wise Sales")
    ax.set_xlabel("Sales")
    ax.set_ylabel("Product")
    fig.tight_layout()
    return fig


def category_sales_chart(dataframe: pd.DataFrame, top_n: int = 10):
    apply_chart_style()
    if CATEGORY_COLUMN not in dataframe.columns:
        return None
    category_sales = (
        dataframe.groupby(CATEGORY_COLUMN)[TARGET_COLUMN].sum().sort_values(ascending=False).head(top_n).reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=category_sales, y=CATEGORY_COLUMN, x=TARGET_COLUMN, ax=ax, color="#8B5CF6")
    ax.set_title("Category-wise Sales")
    ax.set_xlabel("Sales")
    ax.set_ylabel("Category")
    fig.tight_layout()
    return fig


def region_sales_chart(dataframe: pd.DataFrame):
    apply_chart_style()
    if REGION_COLUMN not in dataframe.columns:
        return None
    region_sales = dataframe.groupby(REGION_COLUMN)[TARGET_COLUMN].sum().sort_values(ascending=False).reset_index()
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=region_sales, x=TARGET_COLUMN, y=REGION_COLUMN, ax=ax, color="#0891B2")
    ax.set_title("Region-wise Sales")
    ax.set_xlabel("Sales")
    ax.set_ylabel("Region")
    fig.tight_layout()
    return fig


def revenue_distribution_chart(dataframe: pd.DataFrame):
    apply_chart_style()
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(dataframe[REVENUE_COLUMN], bins=25, kde=True, ax=ax, color="#F59E0B")
    ax.set_title("Revenue Distribution")
    ax.set_xlabel("Revenue")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    return fig


def correlation_heatmap(dataframe: pd.DataFrame):
    apply_chart_style()
    numeric_df = dataframe.select_dtypes(include=["number"])
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="Blues", fmt=".2f", linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    return fig


def top_selling_products_chart(dataframe: pd.DataFrame, top_n: int = 5):
    apply_chart_style()
    top_products = (
        dataframe.groupby(PRODUCT_COLUMN)["Quantity"].sum().sort_values(ascending=False).head(top_n).reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=top_products, x="Quantity", y=PRODUCT_COLUMN, ax=ax, color="#10B981")
    ax.set_title("Top Selling Products by Quantity")
    ax.set_xlabel("Quantity Sold")
    ax.set_ylabel("Product")
    fig.tight_layout()
    return fig


def actual_vs_predicted_chart(y_test, y_pred):
    apply_chart_style()
    comparison = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(comparison.index, comparison["Actual"], label="Actual", linewidth=2.2, color="#111827")
    ax.plot(comparison.index, comparison["Predicted"], label="Predicted", linewidth=2.2, color="#2563EB")
    ax.set_title("Actual vs Predicted Sales")
    ax.set_xlabel("Test Records")
    ax.set_ylabel("Sales")
    ax.legend()
    fig.tight_layout()
    return fig


def error_analysis_chart(y_test, y_pred):
    apply_chart_style()
    errors = y_test.values - y_pred
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(errors, bins=20, kde=True, ax=ax, color="#EF4444")
    ax.set_title("Prediction Error Analysis")
    ax.set_xlabel("Prediction Error")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    return fig


def residual_error_plot(y_test, y_pred):
    apply_chart_style()
    residuals = y_test.values - y_pred
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.scatterplot(x=y_pred, y=residuals, ax=ax, color="#DC2626", s=55)
    ax.axhline(0, color="#111827", linewidth=1.2, linestyle="--")
    ax.set_title("Residual Error Plot")
    ax.set_xlabel("Predicted Sales")
    ax.set_ylabel("Residual Error")
    fig.tight_layout()
    return fig


def model_accuracy_comparison_chart(comparison_df: pd.DataFrame):
    apply_chart_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=comparison_df, x="Model", y="RMSE", ax=ax, color="#2563EB")
    ax.set_title("Forecast Accuracy Comparison - Lower RMSE is Better")
    ax.set_xlabel("Model")
    ax.set_ylabel("RMSE")
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    return fig


def feature_importance_chart(importance_df: pd.DataFrame):
    apply_chart_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=importance_df, x="Importance", y="Feature", ax=ax, color="#16A34A")
    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    return fig


def forecast_chart(forecast_df: pd.DataFrame):
    apply_chart_style()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.lineplot(data=forecast_df, x=DATE_COLUMN, y="Predicted Sales", ax=ax, linewidth=2.5, color="#7C3AED")
    ax.fill_between(forecast_df[DATE_COLUMN], forecast_df["Predicted Sales"], alpha=0.12, color="#7C3AED")
    ax.set_title("Future Sales Forecast")
    ax.set_xlabel("Future Date")
    ax.set_ylabel("Predicted Sales")
    fig.tight_layout()
    return fig
