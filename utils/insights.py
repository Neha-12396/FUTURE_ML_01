"""Automatic business insight generation."""

from __future__ import annotations

import pandas as pd

from utils.config import CATEGORY_COLUMN, DATE_COLUMN, PRODUCT_COLUMN, REVENUE_COLUMN, TARGET_COLUMN


def generate_business_insights(cleaned_df: pd.DataFrame, forecast_df: pd.DataFrame | None = None) -> list[dict]:
    """Create plain-English insights from historical and forecasted sales data."""
    insights: list[dict] = []

    monthly_sales = cleaned_df.groupby(cleaned_df[DATE_COLUMN].dt.to_period("M"))[TARGET_COLUMN].sum()
    highest_month = monthly_sales.idxmax()
    lowest_month = monthly_sales.idxmin()
    insights.append(
        {
            "title": "Highest Sales Month",
            "value": str(highest_month),
            "detail": f"Sales peaked at {monthly_sales.max():,.2f}, indicating strongest demand in this period.",
        }
    )

    insights.append(
        {
            "title": "Lowest Sales Month",
            "value": str(lowest_month),
            "detail": f"Sales were lowest at {monthly_sales.min():,.2f}, which may need promotion or stock planning.",
        }
    )

    if len(monthly_sales) >= 2 and monthly_sales.iloc[0] != 0:
        growth = ((monthly_sales.iloc[-1] - monthly_sales.iloc[0]) / monthly_sales.iloc[0]) * 100
        trend_label = "increase" if growth >= 0 else "decrease"
        insights.append(
            {
                "title": "Sales Growth",
                "value": f"{growth:,.2f}%",
                "detail": f"Sales show an overall {trend_label} from the first to latest month.",
            }
        )

    product_sales = cleaned_df.groupby(PRODUCT_COLUMN)[TARGET_COLUMN].sum().sort_values()
    if not product_sales.empty:
        low_products = ", ".join(product_sales.head(3).index.astype(str).tolist())
        top_product = product_sales.idxmax()
        insights.append(
            {
                "title": "Product Performance",
                "value": str(top_product),
                "detail": f"Top product by sales is {top_product}. Low performers include: {low_products}.",
            }
        )

    if CATEGORY_COLUMN in cleaned_df.columns:
        category_sales = cleaned_df.groupby(CATEGORY_COLUMN)[TARGET_COLUMN].sum().sort_values(ascending=False)
        if not category_sales.empty:
            insights.append(
                {
                    "title": "Best Category",
                    "value": str(category_sales.index[0]),
                    "detail": f"{category_sales.index[0]} is the strongest category with {category_sales.iloc[0]:,.2f} sales.",
                }
            )

    revenue_trend = cleaned_df.groupby(cleaned_df[DATE_COLUMN].dt.to_period("M"))[REVENUE_COLUMN].sum()
    insights.append(
        {
            "title": "Revenue Trend",
            "value": f"{revenue_trend.iloc[-1]:,.2f}",
            "detail": f"Latest monthly revenue compared with best month revenue of {revenue_trend.max():,.2f}.",
        }
    )

    if forecast_df is not None and len(forecast_df) >= 2:
        forecast_change = forecast_df["Predicted Sales"].iloc[-1] - forecast_df["Predicted Sales"].iloc[0]
        direction = "increase" if forecast_change >= 0 else "decrease"
        insights.append(
            {
                "title": "Future Demand Outlook",
                "value": direction.title(),
                "detail": f"Forecast suggests demand may {direction} by {abs(forecast_change):,.2f} sales units.",
            }
        )

    return insights


def insights_to_report(insights: list[dict]) -> str:
    """Convert insight cards into a downloadable plain-text business report."""
    lines = [
        "AI-Based Sales & Demand Forecasting Dashboard",
        "Business Insights Report",
        "",
    ]
    for insight in insights:
        lines.append(f"{insight['title']}: {insight['value']}")
        lines.append(f"- {insight['detail']}")
        lines.append("")
    return "\n".join(lines)
