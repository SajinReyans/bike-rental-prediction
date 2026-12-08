"""
Seasonal Naive Forecasting Engine

Two-week seasonal average baseline model.
For each hour, averages demand from 1 week and 2 weeks ago.
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional


class SeasonalNaiveForecaster:
    """
    Two-week seasonal average forecaster.
    
    For each forecast hour H:
        prediction = mean(demand[H - 168 hours], demand[H - 336 hours])
    
    Where 168 hours = 1 week, 336 hours = 2 weeks.
    """
    
    def __init__(self, config_path: str):
        """
        Initialize Seasonal Naive forecaster.
        
        Args:
            config_path: Path to seasonal configuration JSON
        """
        self.config_path = Path(config_path)
        self.config = None
        self.lags = [168, 336]  # Default: 1 week and 2 weeks
        self._load_config()
    
    def _load_config(self):
        """Load seasonal configuration."""
        with open(self.config_path, 'r') as f:
            self.config = json.load(f)
        
        self.lags = self.config.get('reference_lags_hours', [168, 336])
        self.reference_weeks = self.config.get('reference_weeks', 2)
    
    def load_model(self):
        """
        No actual model to load - just configuration.
        This method exists for interface compatibility.
        """
        if self.config is None:
            self._load_config()
    
    def forecast(
        self,
        history: pd.DataFrame,
        start_time: datetime,
        hours: int = 24,
        weather: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Generate seasonal naive predictions.
        
        Args:
            history: Historical demand DataFrame with 'cnt' column and timestamp index
            start_time: Starting timestamp for forecast
            hours: Number of hours to forecast
            weather: Weather data (not used by seasonal naive)
        
        Returns:
            DataFrame with columns [timestamp, predicted_cnt]
        """
        # Ensure model/config is loaded
        if self.config is None:
            self.load_model()
        
        # Warn if weather provided
        if weather is not None:
            print("WARNING: Seasonal Naive does not use weather data.")
        
        predictions = []
        
        for h in range(hours):
            timestamp = start_time + pd.Timedelta(hours=h)
            
            # Get demand from corresponding hours in previous weeks
            lag_values = []
            
            for lag in self.lags:
                lag_timestamp = timestamp - pd.Timedelta(hours=lag)
                
                # Check if observation exists
                if lag_timestamp in history.index:
                    lag_values.append(history.loc[lag_timestamp, 'cnt'])
            
            # Calculate prediction
            if len(lag_values) > 0:
                # Average available lag values
                predicted_cnt = np.mean(lag_values)
            else:
                # Fallback: use overall historical mean
                predicted_cnt = history['cnt'].mean()
            
            # Ensure non-negative
            predicted_cnt = max(0, predicted_cnt)
            
            predictions.append({
                'timestamp': timestamp,
                'predicted_cnt': predicted_cnt
            })
        
        return pd.DataFrame(predictions)
    
    def validate_history(
        self,
        history: pd.DataFrame,
        start_time: datetime
    ) -> tuple[bool, str]:
        """
        Check if sufficient historical data exists.
        
        Seasonal Naive requires observations 2 weeks (336 hours) before start_time.
        
        Returns:
            (is_valid, message)
        """
        if history.empty:
            return False, "No historical data available"
        
        # Need data from 2 weeks ago
        required_time = start_time - pd.Timedelta(hours=336)
        
        earliest_obs = history.index.min()
        
        if earliest_obs > required_time:
            missing_days = int((required_time - earliest_obs).total_seconds() / 86400)
            return False, (
                f"Historical data starts at {earliest_obs}, "
                f"but need data from {required_time}. "
                f"Missing ~{missing_days} days of history."
            )
        
        return True, "Sufficient historical data available"
    
    def get_model_info(self) -> dict:
        """Return model metadata and evaluation metrics."""
        return {
            "name": "Seasonal Naive",
            "full_name": "Two-Week Seasonal Average",
            "category": "Baseline Forecasting",
            "description": "Averages demand from corresponding hours in previous weeks",
            "test_mae": 55.61,
            "test_rmse": 95.34,
            "test_r2": 0.840,
            "test_mape": 32.16,
            "supports_weather": False,
            "reference_weeks": self.reference_weeks,
            "reference_lags": self.lags
        }

