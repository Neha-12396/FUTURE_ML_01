"""Machine learning training and evaluation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from utils.config import MODEL_FEATURES, TARGET_COLUMN


def train_forecasting_models(dataframe: pd.DataFrame) -> dict:
    """Train Linear Regression and Random Forest models and compare them."""
    model_df = dataframe.dropna(subset=MODEL_FEATURES + [TARGET_COLUMN]).copy()

    if len(model_df) < 10:
        raise ValueError("At least 10 valid rows are required for model training.")

    features = model_df[MODEL_FEATURES]
    target = model_df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, shuffle=False
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=180,
            random_state=42,
            max_depth=12,
            min_samples_leaf=2,
            n_jobs=-1,
        ),
    }

    trained_models = {}
    predictions = {}
    metrics = []

    for model_name, model in models.items():
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        trained_models[model_name] = model
        predictions[model_name] = y_pred

        mse = mean_squared_error(y_test, y_pred)
        metrics.append(
            {
                "Model": model_name,
                "MAE": mean_absolute_error(y_test, y_pred),
                "MSE": mse,
                "RMSE": np.sqrt(mse),
                "R2 Score": r2_score(y_test, y_pred),
            }
        )

    comparison_df = pd.DataFrame(metrics).sort_values("RMSE").reset_index(drop=True)
    best_model_name = comparison_df.loc[0, "Model"]

    return {
        "models": trained_models,
        "best_model_name": best_model_name,
        "best_model": trained_models[best_model_name],
        "comparison": comparison_df,
        "x_test": x_test,
        "y_test": y_test,
        "predictions": predictions,
        "best_predictions": predictions[best_model_name],
    }


def random_forest_feature_importance(training_result: dict) -> pd.DataFrame:
    """Return Random Forest feature importance values when the model is available."""
    model = training_result["models"].get("Random Forest Regressor")
    if model is None or not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["Feature", "Importance"])

    return (
        pd.DataFrame({"Feature": MODEL_FEATURES, "Importance": model.feature_importances_})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
