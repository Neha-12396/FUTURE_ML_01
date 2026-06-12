"""Automatic column detection and mapping for common sales datasets."""

from __future__ import annotations

import re

import pandas as pd

from utils.config import (
    CATEGORY_COLUMN,
    DATE_COLUMN,
    PRODUCT_COLUMN,
    QUANTITY_COLUMN,
    REGION_COLUMN,
    REVENUE_COLUMN,
    TARGET_COLUMN,
)


CANONICAL_COLUMNS = [DATE_COLUMN, PRODUCT_COLUMN, TARGET_COLUMN, REVENUE_COLUMN, QUANTITY_COLUMN]
OPTIONAL_CANONICAL_COLUMNS = [CATEGORY_COLUMN, REGION_COLUMN]

COLUMN_CANDIDATES = {
    DATE_COLUMN: [
        "date",
        "orderdate",
        "order_date",
        "invoicedate",
        "invoice_date",
        "transactiondate",
        "transaction_date",
        "salesdate",
        "sales_date",
    ],
    PRODUCT_COLUMN: [
        "product",
        "productname",
        "product_name",
        "item",
        "itemname",
        "item_name",
        "description",
        "family",
        "sku",
    ],
    TARGET_COLUMN: ["sales", "demand", "unitsold", "units_sold", "target"],
    REVENUE_COLUMN: ["revenue", "sales", "amount", "total", "totalamount", "total_amount", "grosssales", "gross_sales"],
    QUANTITY_COLUMN: ["quantity", "qty", "orderquantity", "order_quantity", "units", "unitssold", "units_sold"],
    CATEGORY_COLUMN: ["category", "subcategory", "sub_category", "segment", "family", "department"],
    REGION_COLUMN: ["region", "country", "state", "city", "market", "territory", "store_nbr", "store"],
}


def normalize_column_name(column_name: str) -> str:
    """Normalize names so Order Date, order_date, and Order-Date compare cleanly."""
    return re.sub(r"[^a-z0-9]", "", str(column_name).lower())


def detect_column_mapping(dataframe: pd.DataFrame) -> dict[str, str]:
    """Detect source columns that match the app's canonical business fields."""
    normalized_lookup = {normalize_column_name(column): column for column in dataframe.columns}
    mapping: dict[str, str] = {}

    for canonical_column, candidates in COLUMN_CANDIDATES.items():
        for candidate in candidates:
            normalized_candidate = normalize_column_name(candidate)
            if normalized_candidate in normalized_lookup:
                mapping[canonical_column] = normalized_lookup[normalized_candidate]
                break

    return mapping


def apply_column_mapping(dataframe: pd.DataFrame, mapping: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    """Create a canonical dataframe while preserving useful business columns."""
    mapped_df = dataframe.copy()
    messages: list[str] = []

    for canonical_column, source_column in mapping.items():
        if source_column in dataframe.columns:
            mapped_df[canonical_column] = dataframe[source_column]
        messages.append(f"Detected {source_column} column mapped to {canonical_column}.")

    mapped_df, derived_messages = derive_missing_business_columns(mapped_df)
    mapped_df = coerce_business_column_types(mapped_df)
    messages.extend(derived_messages)
    return mapped_df, messages


def derive_missing_business_columns(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Derive common missing fields so public business datasets remain usable."""
    mapped_df = dataframe.copy()
    messages: list[str] = []

    if REVENUE_COLUMN not in mapped_df.columns and TARGET_COLUMN in mapped_df.columns:
        mapped_df[REVENUE_COLUMN] = mapped_df[TARGET_COLUMN]
        messages.append("Revenue was not found, so Sales was copied to Revenue for dashboard analysis.")

    if TARGET_COLUMN not in mapped_df.columns and REVENUE_COLUMN in mapped_df.columns:
        mapped_df[TARGET_COLUMN] = mapped_df[REVENUE_COLUMN]
        messages.append("Sales was not found, so Revenue was copied to Sales for forecasting.")

    unit_price_column = find_unit_price_column(mapped_df)
    if REVENUE_COLUMN not in mapped_df.columns and QUANTITY_COLUMN in mapped_df.columns and unit_price_column:
        quantity = pd.to_numeric(mapped_df[QUANTITY_COLUMN].astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")
        unit_price = pd.to_numeric(mapped_df[unit_price_column].astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")
        mapped_df[REVENUE_COLUMN] = quantity * unit_price
        mapped_df[TARGET_COLUMN] = mapped_df[REVENUE_COLUMN]
        messages.append(f"Revenue and Sales were calculated from Quantity x {unit_price_column}.")

    if QUANTITY_COLUMN not in mapped_df.columns and TARGET_COLUMN in mapped_df.columns:
        mapped_df[QUANTITY_COLUMN] = 1
        messages.append("Quantity was not found, so a default quantity of 1 was created for each row.")

    if PRODUCT_COLUMN not in mapped_df.columns and CATEGORY_COLUMN in mapped_df.columns:
        mapped_df[PRODUCT_COLUMN] = mapped_df[CATEGORY_COLUMN]
        messages.append("Product was not found, so Category was used as the Product field.")

    return mapped_df, messages


def find_unit_price_column(dataframe: pd.DataFrame) -> str | None:
    """Find common unit-price columns in retail datasets."""
    unit_price_candidates = {"unitprice", "unit_price", "price", "unitcost", "unit_cost"}
    for column in dataframe.columns:
        if normalize_column_name(column) in {normalize_column_name(candidate) for candidate in unit_price_candidates}:
            return column
    return None


def coerce_business_column_types(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Convert mapped business fields into model-friendly types where possible."""
    typed_df = dataframe.copy()

    if DATE_COLUMN in typed_df.columns:
        typed_df[DATE_COLUMN] = pd.to_datetime(typed_df[DATE_COLUMN], errors="coerce")

    for column in [TARGET_COLUMN, REVENUE_COLUMN, QUANTITY_COLUMN]:
        if column in typed_df.columns:
            cleaned_series = typed_df[column].astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
            typed_df[column] = pd.to_numeric(cleaned_series, errors="coerce")

    return typed_df


def map_business_columns(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    """Detect, map, and derive columns for a business forecasting dataset."""
    mapping = detect_column_mapping(dataframe)
    mapped_df, messages = apply_column_mapping(dataframe, mapping)
    return mapped_df, mapping, messages
