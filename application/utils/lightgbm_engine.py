"""
LightGBM Forecasting Engine

Refactored from existing forecasting.py to support both
standard and weather-enhanced LightGBM models.
"""

import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional


def add_calendar_features(timestamp: datetime) -> pd.DataFrame:
    """Generate calendar features for a single timestamp."""
    return pd.DataFrame({
        "hour": [timestamp.hour],
        "day_of_week": [timestamp.dayofweek],
        "hour_sin": [np.sin(2 * np.pi * timestamp.hour / 24)],
        "hour_cos": [np.cos(2 * np.pi * timestamp.hour / 24)]
    }, index=[timestamp])

def generate_lag_features(
    timestamp: datetime,
    history: pd.DataFrame,
    lags: list = [1, 24, 48, 168, 336]
) -> dict:
    """
    Generate lag features for a single timestamp.
    
    Args:
        timestamp: Target timestamp
        history: Historical demand with 'cnt' column
        lags: List of lag hours
    
    Returns:
        Dictionary of lag features
    """
    lag_features = {}
    
    for lag in lags:
        lag_timestamp = timestamp - pd.Timedelta(hours=lag)
        
        if lag_timestamp in history.index:
            lag_features[f"lag_{lag}"] = history.loc[lag_timestamp, 'cnt']
        else:
            # Missing lag - use NaN or mean
            lag_features[f"lag_{lag}"] = history['cnt'].mean()
    
    return lag_features


def generate_rolling_features(
    timestamp: datetime,
    history: pd.DataFrame,
    windows: list = [6, 24, 168]
) -> dict:
    """
    Generate rolling statistics features.
    
    Args:
        timestamp: Target timestamp
        history: Historical demand
        windows: Rolling window sizes in hours
    
    Returns:
        Dictionary of rolling features
    """
    rolling_features = {}
    
    # Get observations before timestamp
    previous = history.loc[history.index < timestamp, 'cnt']
    
    for window in windows:
        recent = previous.tail(window)
        
        if len(recent) > 0:
            rolling_features[f"rolling_mean_{window}"] = recent.mean()
            rolling_features[f"rolling_std_{window}"] = recent.std()
        else:
            rolling_features[f"rolling_mean_{window}"] = history['cnt'].mean()
            rolling_features[f"rolling_std_{window}"] = history['cnt'].std()
    
    return rolling_features


def generate_historical_features(
    timestamp: datetime,
    history: pd.DataFrame
) -> pd.DataFrame:
    """
    Generate complete feature set for a single timestamp.
    
    Combines calendar, lag, and rolling features.
    """
    # Calendar features
    features = add_calendar_features(timestamp)
    
    # Lag features
    lag_dict = generate_lag_features(timestamp, history)
    for key, value in lag_dict.items():
        features[key] = value
    
    # Rolling features
    rolling_dict = generate_rolling_features(timestamp, history)
    for key, value in rolling_dict.items():
        features[key] = value
    
    return features


class LightGBMForecaster:
    """
    LightGBM regressor with temporal and lag features.
    Uses recursive forecasting strategy.
    """
    
    def __init__(self, model_path: str):
        """
        Initialize LightGBM forecaster.
        
        Args:
            model_path: Path to saved LightGBM model bundle
        """
        self.model_path = Path(model_path)
        self.model = None
        self.features = None
        self.metadata = {}
    
    def load_model(self):
        """Load LightGBM model bundle."""
        if self.model is not None:
            return  # Already loaded
        
        try:
            bundle = joblib.load(self.model_path)
            self.model = bundle['model']
            self.features = bundle['features']
            self.metadata = bundle.get('metadata', {})
            
            print(f"LightGBM model loaded. Features: {len(self.features)}")
        except Exception as e:
            raise RuntimeError(f"Failed to load LightGBM model: {e}")
    
    def forecast(
        self,
        history: pd.DataFrame,
        start_time: datetime,
        hours: int = 24,
        weather: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Generate recursive hourly predictions.
        
        Args:
            history: Historical demand with 'cnt' column and timestamp index
            start_time: Starting timestamp
            hours: Number of hours to forecast
            weather: Weather data (not used by standard LightGBM)
        
        Returns:
            DataFrame with columns [timestamp, predicted_cnt]
        """
        # Ensure model is loaded
        if self.model is None:
            self.load_model()
        
        # Warn if weather provided
        if weather is not None:
            print("WARNING: Standard LightGBM model does not use weather data.")
        
        # Create working copy of history
        history_copy = history[['cnt']].copy().sort_index()
        
        predictions = []
        
        # Generate forecast index
        forecast_index = pd.date_range(
            start=start_time,
            periods=hours,
            freq='h'
        )
        
        for timestamp in forecast_index:
            # Generate features for this timestamp
            features_df = generate_historical_features(timestamp, history_copy)
            
            # Ensure feature order matches model
            X_future = features_df[self.features]
            
            # Predict
            prediction = float(self.model.predict(X_future)[0])
            
            # Clip to non-negative
            prediction = max(0, prediction)
            
            predictions.append(prediction)
            
            # Add prediction to history for next iteration
            history_copy.loc[timestamp, 'cnt'] = prediction
        
        # Create result DataFrame
        result = pd.DataFrame({
            'timestamp': forecast_index,
            'predicted_cnt': predictions
        })
        
        return result
    
    def validate_history(
        self,
        history: pd.DataFrame,
        start_time: datetime
    ) -> tuple[bool, str]:
        """
        Check if sufficient historical data exists.
        
        LightGBM needs at least 336 hours (2 weeks) of history for lag features.
        """
        if history.empty:
            return False, "No historical data available"
        
        required_time = start_time - pd.Timedelta(hours=336)
        earliest_obs = history.index.min()
        
        if earliest_obs > required_time:
            return False, (
                f"LightGBM requires 2 weeks of historical data. "
                f"History starts at {earliest_obs}, need data from {required_time}."
            )
        
        return True, "Sufficient historical data available"
    
    def get_model_info(self) -> dict:
        """Return model metadata and evaluation metrics."""
        return {
            "name": "LightGBM",
            "full_name": "Light Gradient Boosting Machine",
            "category": "Machine Learning",
            "description": "Uses temporal features and historical demand patterns",
            "test_mae": 55.62,
            "test_rmse": 89.54,
            "test_r2": 0.859,
            "test_mape": 39.58,
            "supports_weather": False,
            "num_features": len(self.features) if self.features else 15,
            "features": self.features
        }


class LightGBMWeatherForecaster(LightGBMForecaster):
    """
    Weather-enhanced LightGBM forecaster.
    
    NOTE: This model must be trained first in PHASE 4.
    Will raise error if model file doesn't exist.
    """
    
    def forecast(
        self,
        history: pd.DataFrame,
        start_time: datetime,
        hours: int = 24,
        weather: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Generate weather-aware predictions.
        
        Args:
            history: Historical demand
            start_time: Starting timestamp
            hours: Number of hours
            weather: REQUIRED - Weather DataFrame with matching timestamps
        
        Returns:
            DataFrame with predictions
        """
        if weather is None:
            raise ValueError(
                "Weather data required for weather-enhanced model. "
                "Use standard LightGBM model if weather is unavailable."
            )
        
        # Ensure model is loaded
        if self.model is None:
            self.load_model()
        
        # Verify weather has required timestamps
        forecast_index = pd.date_range(start=start_time, periods=hours, freq='h')
        
        missing_weather = [ts for ts in forecast_index if ts not in weather.index]
        if missing_weather:
            raise ValueError(
                f"Weather data missing for {len(missing_weather)} timestamps. "
                f"First missing: {missing_weather[0]}"
            )
        
        # Create working copy of history
        history_copy = history[['cnt']].copy().sort_index()
        
        predictions = []
        
        for timestamp in forecast_index:
            # Generate temporal and lag features
            features_df = generate_historical_features(timestamp, history_copy)
            
            # Add weather features
            weather_row = weather.loc[timestamp]
            features_df['temperature'] = weather_row.get('temperature', 0)
            features_df['humidity'] = weather_row.get('humidity', 0)
            features_df['windspeed'] = weather_row.get('windspeed', 0)
            features_df['precipitation'] = weather_row.get('precipitation', 0)
            
            # Ensure feature order matches model
            X_future = features_df[self.features]
            
            # Predict
            prediction = float(self.model.predict(X_future)[0])
            prediction = max(0, prediction)
            
            predictions.append(prediction)
            
            # Add to history
            history_copy.loc[timestamp, 'cnt'] = prediction
        
        result = pd.DataFrame({
            'timestamp': forecast_index,
            'predicted_cnt': predictions
        })
        
        return result
    
    def get_model_info(self) -> dict:
        """Return weather-enhanced model info."""
        info = super().get_model_info()
        info.update({
            "name": "LightGBM + Weather",
            "supports_weather": True,
            "weather_features": ["temperature", "humidity", "windspeed", "precipitation"],
            "description": "Uses temporal, historical demand, and weather features"
        })
        return info

