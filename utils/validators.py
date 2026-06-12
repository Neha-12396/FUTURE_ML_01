"""Business schema validation helpers for flexible uploaded datasets."""

from __future__ import annotations

import pandas as pd

from utils.config import (
    CATEGORY_COLUMN,
    DATE_COLUMN,
    OPTIONAL_COLUMNS,
    PRODUCT_COLUMN,
    QUANTITY_COLUMN,
    REGION_COLUMN,
    REVENUE_COLUMN,
    TARGET_COLUMN,
)


LOGICAL_REQUIRED_FIELDS = {
    "date field": DATE_COLUMN,
    "sales/revenue field": REVENUE_COLUMN,
    "product field": PRODUCT_COLUMN,
    "quantity field": QUANTITY_COLUMN,
}


def validate_business_schema(dataframe: pd.DataFrame) -> dict:
    """Validate canonical business fields after automatic column mapping."""
    missing_required = [
        canonical_column for canonical_column in LOGICAL_REQUIRED_FIELDS.values() if canonical_column not in dataframe.columns
    ]
    missing_optional = [column for column in OPTIONAL_COLUMNS if column not in dataframe.columns]
    detected_required = [
        canonical_column for canonical_column in LOGICAL_REQUIRED_FIELDS.values() if canonical_column in dataframe.columns
    ]

    return {
        "is_valid": len(missing_required) == 0,
        "detected_required": detected_required,
        "missing_required": missing_required,
        "missing_optional": missing_optional,
    }


def validation_results_table(mapping: dict[str, str], validation: dict) -> pd.DataFrame:
    """Build a compact validation table for Streamlit display."""
    rows = []
    for logical_name, canonical_column in LOGICAL_REQUIRED_FIELDS.items():
        rows.append(
            {
                "Logical Field": logical_name,
                "Mapped Column": canonical_column if canonical_column in validation["detected_required"] else "Missing",
                "Original Column": mapping.get(canonical_column, "Derived" if canonical_column in validation["detected_required"] else "Not found"),
                "Status": "Detected" if canonical_column in validation["detected_required"] else "Missing",
            }
        )

    for optional_column in [CATEGORY_COLUMN, REGION_COLUMN]:
        rows.append(
            {
                "Logical Field": f"optional {optional_column.lower()} field",
                "Mapped Column": optional_column if optional_column not in validation["missing_optional"] else "Missing",
                "Original Column": mapping.get(optional_column, "Not found"),
                "Status": "Optional detected" if optional_column not in validation["missing_optional"] else "Optional missing",
            }
        )

    return pd.DataFrame(rows)

