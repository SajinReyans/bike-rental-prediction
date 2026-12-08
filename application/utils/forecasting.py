"""
Unified Forecasting Interface

Factory pattern for creating appropriate forecasting model instances.
Provides consistent interface across SARIMA, Seasonal Naive, and LightGBM.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Optional, Tuple
from datetime import datetime

from .sarima_engine import SARIMAForecaster
from .seasonal_engine import SeasonalNaiveForecaster
from .lightgbm_engine import LightGBMForecaster, LightGBMWeatherForecaster

# Default model paths (relative to project root)
PROJECT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_PATHS = {
    'sarima': PROJECT_DIR / 'models' / 'best_sarima_model.pkl',
    'seasonal': PROJECT_DIR / 'models' / 'best_seasonal_config.json',
    'lightgbm': PROJECT_DIR / 'models' / 'best_lightgbm_model.pkl',
    'lightgbm_weather': PROJECT_DIR / 'models' / 'lightgbm_weather_model.pkl'
}


def get_forecaster(model_name: str, use_weather: bool = False):
    """
    Factory function to create appropriate forecaster instance.
    
    Args:
        model_name: One of 'sarima', 'seasonal', 'lightgbm'
        use_weather: If True and model='lightgbm', use weather-enhanced model
    
    Returns:
        Forecaster instance with unified interface
    
    Raises:
        ValueError: If model_name is invalid
        FileNotFoundError: If model file doesn't exist
    """
    if model_name == 'sarima':
        model_path = DEFAULT_PATHS['sarima']
        if not model_path.exists():
            raise FileNotFoundError(f"SARIMA model not found: {model_path}")
        return SARIMAForecaster(str(model_path))
    
    elif model_name == 'seasonal':
        config_path = DEFAULT_PATHS['seasonal']
        if not config_path.exists():
            raise FileNotFoundError(f"Seasonal config not found: {config_path}")
        return SeasonalNaiveForecaster(str(config_path))
    
    elif model_name == 'lightgbm':
        if use_weather:
            model_path = DEFAULT_PATHS['lightgbm_weather']
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Weather-enhanced LightGBM model not found: {model_path}. "
                    f"This model must be trained first. Use standard LightGBM or "
                    f"run weather model training."
                )
            return LightGBMWeatherForecaster(str(model_path))
        else:
            model_path = DEFAULT_PATHS['lightgbm']
            if not model_path.exists():
                raise FileNotFoundError(f"LightGBM model not found: {model_path}")
            return LightGBMForecaster(str(model_path))
    
    else:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Valid options: 'sarima', 'seasonal', 'lightgbm'"
        )

def load_historical_data(data_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load historical bike demand data.
    
    Args:
        data_path: Path to hour.csv (default: data/hour.csv)
    
    Returns:
        DataFrame with timestamp index and 'cnt' column
    """
    if data_path is None:
        data_path = PROJECT_DIR / 'data' / 'hour.csv'
    
    df = pd.read_csv(data_path)
    
    # Create timestamp from date + hour
    df["timestamp"] = (
        pd.to_datetime(df["dteday"]) +
        pd.to_timedelta(df["hr"], unit="h")
    )
    
    # Create clean history DataFrame
    history = (
        df[["timestamp", "cnt"]]
        .set_index("timestamp")
        .sort_index()
    )
    
    return history


def merge_with_operational_data(
    historical_data: pd.DataFrame,
    operational_data: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge original historical data with newly collected operational data.
    
    Args:
        historical_data: Original dataset (2011-2012)
        operational_data: Newly collected actuals
    
    Returns:
        Combined DataFrame with all observations
    """
    # Combine both datasets
    combined = pd.concat([historical_data, operational_data])
    
    # Remove duplicates (keep operational data if overlap)
    combined = combined[~combined.index.duplicated(keep='last')]
    
    # Sort by timestamp
    combined = combined.sort_index()
    
    return combined


# Legacy compatibility functions (for existing app.py)

def load_forecasting_engine(data_path, model_path):
    """
    Legacy function for backward compatibility.
    Load historical demand and LightGBM model bundle.
    
    DEPRECATED: Use load_historical_data() and get_forecaster() instead.
    """
    df = pd.read_csv(data_path)

    df["timestamp"] = (
        pd.to_datetime(df["dteday"]) +
        pd.to_timedelta(df["hr"], unit="h")
    )

    history = (
        df[["timestamp", "cnt"]]
        .set_index("timestamp")
        .sort_index()
    )

    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_cols = bundle["features"]

    return history, model, feature_cols


def add_calendar_features(timestamp):
    """Legacy calendar features (kept for compatibility)."""
    return pd.DataFrame({
        "hour": [timestamp.hour],
        "day_of_week": [timestamp.dayofweek],
        "hour_sin": [np.sin(2 * np.pi * timestamp.hour / 24)],
        "hour_cos": [np.cos(2 * np.pi * timestamp.hour / 24)]
    }, index=[timestamp])

def generate_historical_features(timestamp, history):
    """Legacy feature generation (kept for compatibility)."""
    result = add_calendar_features(timestamp)

    for lag in [1, 24, 48, 168, 336]:
        lag_timestamp = timestamp - pd.Timedelta(hours=lag)
        result[f"lag_{lag}"] = history["cnt"].reindex([lag_timestamp]).values

    previous = history.loc[history.index < timestamp, "cnt"]

    for window in [6, 24, 168]:
        recent = previous.tail(window)
        result[f"rolling_mean_{window}"] = recent.mean()
        result[f"rolling_std_{window}"] = recent.std()

    return result


def forecast_next_hours(history, model, feature_cols, hours=24):
    """Legacy forecast function (kept for compatibility)."""
    history = history[["cnt"]].copy().sort_index()
    predictions = []
    generated_features = []

    start_time = history.index.max() + pd.Timedelta(hours=1)
    future_index = pd.date_range(start=start_time, periods=hours, freq="h")

    for timestamp in future_index:
        features = generate_historical_features(timestamp, history)
        X_future = features[feature_cols]
        prediction = float(model.predict(X_future)[0])
        prediction = max(prediction, 0)
        predictions.append(prediction)
        generated_features.append(X_future.iloc[0].copy())
        history.loc[timestamp, "cnt"] = prediction

    predictions_df = pd.DataFrame(
        {"predicted_cnt": predictions},
        index=future_index
    )

    features_df = pd.DataFrame(generated_features, index=future_index)

    return predictions_df, features_df

