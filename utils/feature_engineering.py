"""Feature engineering utilities for business time-series forecasting."""

from __future__ import annotations

import pandas as pd

from utils.config import DATE_COLUMN


def create_time_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Create calendar features commonly used for sales and demand forecasting."""
    engineered_df = dataframe.copy()
    engineered_df[DATE_COLUMN] = pd.to_datetime(engineered_df[DATE_COLUMN], errors="coerce")
    engineered_df["Year"] = engineered_df[DATE_COLUMN].dt.year
    engineered_df["Month"] = engineered_df[DATE_COLUMN].dt.month
    engineered_df["Day"] = engineered_df[DATE_COLUMN].dt.day
    engineered_df["Week"] = engineered_df[DATE_COLUMN].dt.isocalendar().week.astype(int)
    engineered_df["Quarter"] = engineered_df[DATE_COLUMN].dt.quarter
    engineered_df["DayOfWeek"] = engineered_df[DATE_COLUMN].dt.dayofweek
    engineered_df["IsWeekend"] = engineered_df["DayOfWeek"].isin([5, 6]).astype(int)
    engineered_df["DayType"] = engineered_df["IsWeekend"].map({1: "Weekend", 0: "Weekday"})
    engineered_df["Season"] = engineered_df["Month"].map(month_to_season)
    engineered_df["SeasonCode"] = engineered_df["Season"].map(
        {"Winter": 1, "Spring": 2, "Summer": 3, "Monsoon": 4, "Festive": 5}
    )
    return engineered_df


def month_to_season(month: int) -> str:
    """Map month numbers to business-friendly seasonal demand periods."""
    if month in [12, 1, 2]:
        return "Winter"
    if month in [3, 4, 5]:
        return "Spring"
    if month in [6, 7, 8]:
        return "Summer"
    if month in [9, 10]:
        return "Festive"
    return "Monsoon"
