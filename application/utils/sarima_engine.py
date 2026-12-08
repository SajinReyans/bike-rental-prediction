"""
SARIMA Forecasting Engine

Handles SARIMA model loading and inference.
NOTE: Model file is 1.18 GB - load once and cache.
"""

import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional


class SARIMAForecaster:
    """
    SARIMA time-series forecaster.
    
    Uses the trained SARIMA model to generate hourly bike demand predictions.
    """
    
    def __init__(self, model_path: str):
        """
        Initialize SARIMA forecaster.
        
        Args:
            model_path: Path to saved SARIMA model (1.18 GB pkl file)
        """
        self.model_path = Path(model_path)
        self.model = None
        self._model_info = {
            "name": "SARIMA",
            "full_name": "Seasonal AutoRegressive Integrated Moving Average",
            "category": "Statistical Time-Series Forecasting",
            "test_mae": 85.45,
            "test_rmse": 127.83,
            "test_r2": 0.713,
            "test_mape": 66.42,
            "supports_weather": False,
            "file_size_mb": 1178
        }
    
    def load_model(self):
        """
        Load SARIMA model from disk.
        
        WARNING: This is a 1.18 GB model. Only call once and cache.
        """
        if self.model is not None:
            return  # Already loaded
        
        try:
            print(f"Loading SARIMA model from {self.model_path} (1.18 GB)...")
            self.model = joblib.load(self.model_path)
            print(f"SARIMA model loaded successfully. Type: {type(self.model)}")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load SARIMA model. This likely requires statsmodels.\n"
                f"Error: {e}"
            )
    
    def forecast(
        self,
        history: pd.DataFrame,
        start_time: datetime,
        hours: int = 24,
        weather: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Generate SARIMA predictions.
        
        Args:
            history: Historical demand DataFrame with 'cnt' column and timestamp index
            start_time: Starting timestamp for forecast
            hours: Number of hours to forecast
            weather: Weather data (not used by SARIMA - univariate model)
        
        Returns:
            DataFrame with columns [timestamp, predicted_cnt]
        """
        # Ensure model is loaded
        if self.model is None:
            self.load_model()
        
        # Warn if weather provided (SARIMA doesn't use it)
        if weather is not None:
            print("WARNING: SARIMA is a univariate model and does not use weather data.")
        
        try:
            # Generate forecast
            # The statsmodels SARIMAX model uses forecast() or get_forecast()
            forecast_result = self.model.forecast(steps=hours)
            
            # Create timestamp index
            forecast_index = pd.date_range(
                start=start_time,
                periods=hours,
                freq='h'
            )
            
            # Create result DataFrame
            predictions = pd.DataFrame({
                'timestamp': forecast_index,
                'predicted_cnt': forecast_result
            })
            
            # Ensure non-negative predictions
            predictions['predicted_cnt'] = predictions['predicted_cnt'].clip(lower=0)
            
            return predictions
            
        except AttributeError:
            # Model might use get_forecast instead
            try:
                forecast_result = self.model.get_forecast(steps=hours)
                predicted_mean = forecast_result.predicted_mean
                
                forecast_index = pd.date_range(
                    start=start_time,
                    periods=hours,
                    freq='h'
                )
                
                predictions = pd.DataFrame({
                    'timestamp': forecast_index,
                    'predicted_cnt': predicted_mean.values
                })
                
                predictions['predicted_cnt'] = predictions['predicted_cnt'].clip(lower=0)
                
                return predictions
                
            except Exception as e:
                raise RuntimeError(
                    f"Could not generate SARIMA forecast. "
                    f"Model type: {type(self.model)}. Error: {e}"
                )
    
    def validate_history(
        self,
        history: pd.DataFrame,
        start_time: datetime
    ) -> tuple[bool, str]:
        """
        Check if sufficient historical data exists.
        
        SARIMA requires continuous historical observations up to start_time.
        
        Returns:
            (is_valid, message)
        """
        if history.empty:
            return False, "No historical data available"
        
        last_obs = history.index.max()
        
        # Check if history extends to just before start_time
        expected_last = start_time - pd.Timedelta(hours=1)
        
        if last_obs < expected_last:
            gap_hours = int((expected_last - last_obs).total_seconds() / 3600)
            return False, (
                f"Historical data ends at {last_obs}, "
                f"but forecast starts at {start_time}. "
                f"Gap: {gap_hours} hours. SARIMA requires continuous history."
            )
        
        return True, "Sufficient historical data available"
    
    def get_model_info(self) -> dict:
        """Return model metadata and evaluation metrics."""
        return self._model_info.copy()

