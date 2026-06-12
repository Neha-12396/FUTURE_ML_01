"""Data validation, cleaning, and preprocessing helpers."""

from __future__ import annotations

import pandas as pd

from utils.config import DATE_COLUMN, PRODUCT_COLUMN, REQUIRED_COLUMNS


def validate_required_columns(dataframe: pd.DataFrame) -> tuple[bool, list[str]]:
    """Check whether the uploaded dataset has the expected business columns."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataframe.columns]
    return len(missing_columns) == 0, missing_columns


def missing_values_report(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Create a readable missing-values report."""
    report = dataframe.isna().sum().reset_index()
    report.columns = ["Column", "Missing Values"]
    report["Missing Percentage"] = (report["Missing Values"] / len(dataframe) * 100).round(2)
    return report


def clean_sales_data(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Clean the sales dataset using a simple, explainable business workflow."""
    cleaned_df = dataframe.copy()
    summary: list[str] = []

    original_rows = len(cleaned_df)
    cleaned_df = cleaned_df.drop_duplicates()
    duplicate_count = original_rows - len(cleaned_df)
    summary.append(f"Removed {duplicate_count} duplicate rows.")

    cleaned_df[DATE_COLUMN] = pd.to_datetime(cleaned_df[DATE_COLUMN], errors="coerce")
    invalid_dates = cleaned_df[DATE_COLUMN].isna().sum()
    cleaned_df = cleaned_df.dropna(subset=[DATE_COLUMN])
    summary.append(f"Converted Date column and removed {invalid_dates} rows with invalid dates.")

    if PRODUCT_COLUMN in cleaned_df.columns:
        cleaned_df[PRODUCT_COLUMN] = cleaned_df[PRODUCT_COLUMN].fillna("Unknown Product").astype(str)

    numeric_columns = cleaned_df.select_dtypes(include=["number"]).columns
    for column in numeric_columns:
        missing_before = cleaned_df[column].isna().sum()
        if missing_before > 0:
            cleaned_df[column] = cleaned_df[column].fillna(cleaned_df[column].median())
            summary.append(f"Filled {missing_before} missing values in {column} with median.")

        outliers = detect_outliers_iqr(cleaned_df, column)
        if outliers > 0:
            lower_limit = cleaned_df[column].quantile(0.25) - 1.5 * (
                cleaned_df[column].quantile(0.75) - cleaned_df[column].quantile(0.25)
            )
            upper_limit = cleaned_df[column].quantile(0.75) + 1.5 * (
                cleaned_df[column].quantile(0.75) - cleaned_df[column].quantile(0.25)
            )
            cleaned_df[column] = cleaned_df[column].clip(lower=lower_limit, upper=upper_limit)
            summary.append(f"Detected and capped {outliers} outliers in {column} using the IQR method.")

    text_columns = cleaned_df.select_dtypes(include=["object"]).columns
    for column in text_columns:
        missing_before = cleaned_df[column].isna().sum()
        if missing_before > 0:
            cleaned_df[column] = cleaned_df[column].fillna("Unknown")
            summary.append(f"Filled {missing_before} missing values in {column} with 'Unknown'.")

    cleaned_df = cleaned_df.sort_values(DATE_COLUMN).reset_index(drop=True)
    summary.append("Sorted dataset by Date for time-series forecasting.")

    return cleaned_df, summary


def detect_outliers_iqr(dataframe: pd.DataFrame, column: str) -> int:
    """Count outliers using the interquartile range rule."""
    if column not in dataframe.columns or not pd.api.types.is_numeric_dtype(dataframe[column]):
        return 0

    q1 = dataframe[column].quantile(0.25)
    q3 = dataframe[column].quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0

    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr
    return int(((dataframe[column] < lower_limit) | (dataframe[column] > upper_limit)).sum())


def cleaning_summary(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Build a before-vs-after cleaning summary for the dashboard."""
    return pd.DataFrame(
        {
            "Metric": ["Rows", "Columns", "Missing Values", "Duplicate Rows"],
            "Before Cleaning": [
                raw_df.shape[0],
                raw_df.shape[1],
                int(raw_df.isna().sum().sum()),
                int(raw_df.duplicated().sum()),
            ],
            "After Cleaning": [
                cleaned_df.shape[0],
                cleaned_df.shape[1],
                int(cleaned_df.isna().sum().sum()),
                int(cleaned_df.duplicated().sum()),
            ],
        }
    )


def aggregate_daily_sales(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Aggregate product-level transactions into daily business sales totals."""
    return (
        dataframe.groupby(DATE_COLUMN, as_index=False)
        .agg({"Sales": "sum", "Revenue": "sum", "Quantity": "sum"})
        .sort_values(DATE_COLUMN)
        .reset_index(drop=True)
    )
