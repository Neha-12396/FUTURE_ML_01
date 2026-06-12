"""Shared configuration values used by the Streamlit app."""

REQUIRED_COLUMNS = ["Date", "Product", "Sales", "Revenue", "Quantity"]
OPTIONAL_COLUMNS = ["Category", "Region"]

DATE_COLUMN = "Date"
PRODUCT_COLUMN = "Product"
TARGET_COLUMN = "Sales"
REVENUE_COLUMN = "Revenue"
QUANTITY_COLUMN = "Quantity"
CATEGORY_COLUMN = "Category"
REGION_COLUMN = "Region"

MODEL_FEATURES = [
    "Year",
    "Month",
    "Day",
    "Week",
    "Quarter",
    "DayOfWeek",
    "IsWeekend",
    "SeasonCode",
]
