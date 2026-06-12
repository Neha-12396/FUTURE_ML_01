"""Future sales forecasting helpers."""

from __future__ import annotations

import pandas as pd

from utils.config import DATE_COLUMN, MODEL_FEATURES
from utils.feature_engineering import create_time_features


def generate_future_forecast(model, last_date: pd.Timestamp, periods: int, frequency: str) -> pd.DataFrame:
    """Generate future sales predictions for daily or monthly horizons."""
    if periods <= 0:
        raise ValueError("Prediction horizon must be greater than zero.")

    freq = "D" if frequency == "Days" else "MS"
    start_date = pd.to_datetime(last_date) + pd.tseries.frequencies.to_offset(freq)
    future_dates = pd.date_range(start=start_date, periods=periods, freq=freq)

    future_df = pd.DataFrame({DATE_COLUMN: future_dates})
    future_df = create_time_features(future_df)
    future_df["Predicted Sales"] = model.predict(future_df[MODEL_FEATURES]).clip(min=0)
    return future_df[[DATE_COLUMN, "Predicted Sales", *MODEL_FEATURES]]

