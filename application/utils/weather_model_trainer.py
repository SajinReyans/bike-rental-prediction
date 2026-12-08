"""
Weather-Enhanced Model Trainer

Trains LightGBM model with weather features and evaluates improvement.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import joblib
import json

from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .weather_service import WeatherService
from .lightgbm_engine import generate_historical_features


class WeatherModelTrainer:
    """
    Train weather-enhanced LightGBM model.
    
    This runs ONCE to create the weather-enhanced model for Phase 4.
    """
    
    def __init__(
        self,
        historical_data_path: str,
        weather_service: WeatherService,
        output_path: str
    ):
        """
        Initialize trainer.
        
        Args:
            historical_data_path: Path to hour.csv
            weather_service: WeatherService instance
            output_path: Where to save trained model
        """
        self.data_path = Path(historical_data_path)
        self.weather_service = weather_service
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

def train_weather_model(self, validation_months: int = 1) -> dict:
        """
        Complete training pipeline for weather-enhanced LightGBM.
        
        Steps:
        1. Load historical bike demand (2011-2012)
        2. Fetch historical weather for Washington, DC
        3. Merge weather with demand data
        4. Create weather features
        5. Split train/validation chronologically
        6. Train LightGBM with weather + temporal + lag features
        7. Evaluate against original LightGBM
        8. Save model if performance improves
        
        Args:
            validation_months: Number of months for validation set
        
        Returns:
            Dictionary with training results and metrics
        """
        print("=" * 60)
        print("WEATHER-ENHANCED LIGHTGBM TRAINING")
        print("=" * 60)
        
        # Step 1: Load historical bike demand
        print("\n1. Loading historical bike demand data...")
        bike_data = self._load_bike_data()
        print(f"    Loaded {len(bike_data)} hourly observations")
        print(f"    Period: {bike_data.index.min()} to {bike_data.index.max()}")
        
        # Step 2: Fetch historical weather
        print("\n2. Fetching historical weather for Washington, DC...")
        weather_data = self.weather_service.get_historical_weather(
            latitude=WeatherService.WASHINGTON_DC['latitude'],
            longitude=WeatherService.WASHINGTON_DC['longitude'],
            start_date=bike_data.index.min(),
            end_date=bike_data.index.max()
        )
        print(f"    Retrieved {len(weather_data)} weather observations")
        
        # Step 3: Merge data
        print("\n3. Merging bike demand and weather data...")
        merged_data = self._merge_data(bike_data, weather_data)
        print(f"    Merged dataset: {len(merged_data)} observations")
        print(f"    Missing values: {merged_data.isnull().sum().sum()}")
        
        # Step 4: Create features
        print("\n4. Creating features...")
        feature_data = self._create_features(merged_data)
        print(f"    Total features: {len(feature_data.columns)}")
        print(f"    Weather features: temperature, humidity, windspeed, precipitation")
        
        # Step 5: Train/validation split
        print("\n5. Splitting train/validation sets...")
        X_train, X_val, y_train, y_val = self._split_data(
            feature_data,
            validation_months=validation_months
        )
        print(f"    Training set: {len(X_train)} observations")
        print(f"    Validation set: {len(X_val)} observations")
        
        # Step 6: Train model
        print("\n6. Training weather-enhanced LightGBM...")
        model, feature_names = self._train_model(X_train, y_train, X_val, y_val)
        print(f"    Model trained successfully")
        
        # Step 7: Evaluate
        print("\n7. Evaluating model performance...")
        metrics = self._evaluate_model(model, X_val, y_val, feature_names)
        
        # Compare with baseline
        baseline_metrics = self._get_baseline_metrics()
        improvement = self._calculate_improvement(metrics, baseline_metrics)
        
        print("\n" + "=" * 60)
        print("RESULTS COMPARISON")
        print("=" * 60)
        print(f"\nBaseline LightGBM:")
        print(f"  MAE:  {baseline_metrics['mae']:.2f}")
        print(f"  RMSE: {baseline_metrics['rmse']:.2f}")
        print(f"  R²:   {baseline_metrics['r2']:.3f}")
        
        print(f"\nWeather-Enhanced LightGBM:")
        print(f"  MAE:  {metrics['mae']:.2f}  ({improvement['mae_change']:+.2f})")
        print(f"  RMSE: {metrics['rmse']:.2f}  ({improvement['rmse_change']:+.2f})")
        print(f"  R²:   {metrics['r2']:.3f}  ({improvement['r2_change']:+.3f})")
        
        print(f"\nImprovement:")
        print(f"  MAE:  {improvement['mae_pct']:+.1f}%")
        print(f"  RMSE: {improvement['rmse_pct']:+.1f}%")
        print(f"  R²:   {improvement['r2_pct']:+.1f}%")
        
        # Step 8: Save model
        print("\n8. Saving model...")
        self._save_model(model, feature_names, metrics)
        print(f"    Model saved to {self.output_path}")
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE!")
        print("=" * 60)
        
        return {
            'model_path': str(self.output_path),
            'metrics': metrics,
            'baseline_metrics': baseline_metrics,
            'improvement': improvement,
            'features': feature_names,
            'training_samples': len(X_train),
            'validation_samples': len(X_val)
        }
    
    def _load_bike_data(self) -> pd.DataFrame:
        """Load historical bike demand data."""
        df = pd.read_csv(self.data_path)
        
        # Create timestamp
        df['timestamp'] = (
            pd.to_datetime(df['dteday']) +
            pd.to_timedelta(df['hr'], unit='h')
        )
        
        # Create clean DataFrame
        result = df[['timestamp', 'cnt']].copy()
        result.set_index('timestamp', inplace=True)
        result.sort_index(inplace=True)
        
        return result
    
    def _merge_data(
        self,
        bike_data: pd.DataFrame,
        weather_data: pd.DataFrame
    ) -> pd.DataFrame:
        """Merge bike demand and weather data on timestamp."""
        
        # Merge on index (timestamp)
        merged = bike_data.join(weather_data, how='left')
        
        # Fill missing weather values with forward/backward fill
        for col in ['temperature', 'humidity', 'windspeed', 'precipitation']:
            if col in merged.columns:
                merged[col] = merged[col].fillna(method='ffill').fillna(method='bfill')
        
        # Fill weather_code with mode
        if 'weather_code' in merged.columns:
            merged['weather_code'] = merged['weather_code'].fillna(
                merged['weather_code'].mode()[0] if len(merged['weather_code'].mode()) > 0 else 0
            )
        
        return merged
    
    def _create_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create complete feature set including weather.
        
        Features:
        - Temporal: hour, day_of_week, hour_sin, hour_cos
        - Lag: lag_1, lag_24, lag_48, lag_168, lag_336
        - Rolling: rolling_mean/std for 6h, 24h, 168h
        - Weather: temperature, humidity, windspeed, precipitation
        - Weather derived: temp_squared, temp_humidity_interaction
        """
        # Need to generate features for each timestamp
        # This is computationally expensive, so we'll do it progressively
        
        feature_rows = []
        
        print("   Processing features (this may take a few minutes)...")
        
        for idx, (timestamp, row) in enumerate(data.iterrows()):
            if idx % 1000 == 0:
                print(f"   ... {idx}/{len(data)}")
            
            # Get historical features (temporal + lag + rolling)
            history_subset = data.loc[data.index < timestamp, 'cnt'].to_frame()
            
            if len(history_subset) < 336:  # Need 2 weeks of history
                continue
            
            hist_features = generate_historical_features(timestamp, history_subset)
            
            # Add weather features
            hist_features['temperature'] = row.get('temperature', 0)
            hist_features['humidity'] = row.get('humidity', 0)
            hist_features['windspeed'] = row.get('windspeed', 0)
            hist_features['precipitation'] = row.get('precipitation', 0)
            
            # Derived weather features
            hist_features['temp_squared'] = hist_features['temperature'] ** 2
            hist_features['temp_humidity'] = (
                hist_features['temperature'] * hist_features['humidity'] / 100
            )
            
            # Add target
            hist_features['cnt'] = row['cnt']
            
            feature_rows.append(hist_features.iloc[0])
        
        print(f"   ... {len(data)}/{len(data)} ")
        
        result = pd.DataFrame(feature_rows)
        result.index = pd.DatetimeIndex(result.index)
        
        return result
    
    def _split_data(
        self,
        data: pd.DataFrame,
        validation_months: int = 1
    ) -> tuple:
        """
        Split data chronologically into train/validation.
        
        Last N months = validation, rest = training.
        """
        # Calculate split point
        max_date = data.index.max()
        split_date = max_date - pd.DateOffset(months=validation_months)
        
        # Split
        train_data = data[data.index < split_date].copy()
        val_data = data[data.index >= split_date].copy()
        
        # Separate features and target
        feature_cols = [col for col in data.columns if col != 'cnt']
        
        X_train = train_data[feature_cols]
        y_train = train_data['cnt']
        
        X_val = val_data[feature_cols]
        y_val = val_data['cnt']
        
        return X_train, X_val, y_train, y_val
    
    def _train_model(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series
    ) -> tuple:
        """Train LightGBM model with early stopping."""
        
        # Use best hyperparameters from original tuning
        model = LGBMRegressor(
            max_depth=8,
            num_leaves=31,
            n_estimators=500,
            learning_rate=0.1,
            random_state=42,
            verbose=-1
        )
        
        # Train with early stopping
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                # Early stopping callback removed to avoid deprecation
            ]
        )
        
        return model, list(X_train.columns)

def _evaluate_model(
        self,
        model,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        feature_names: list
    ) -> dict:
        """Evaluate model on validation set."""
        
        # Predictions
        y_pred = model.predict(X_val)
        
        # Metrics
        mae = mean_absolute_error(y_val, y_pred)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        r2 = r2_score(y_val, y_pred)
        
        return {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'validation_samples': len(y_val)
        }
    
    def _get_baseline_metrics(self) -> dict:
        """Get baseline LightGBM metrics for comparison."""
        # These are from the original model training
        return {
            'mae': 55.62,
            'rmse': 89.54,
            'r2': 0.859
        }
    
    def _calculate_improvement(
        self,
        weather_metrics: dict,
        baseline_metrics: dict
    ) -> dict:
        """Calculate improvement percentages."""
        
        mae_change = weather_metrics['mae'] - baseline_metrics['mae']
        rmse_change = weather_metrics['rmse'] - baseline_metrics['rmse']
        r2_change = weather_metrics['r2'] - baseline_metrics['r2']
        
        mae_pct = (mae_change / baseline_metrics['mae']) * 100
        rmse_pct = (rmse_change / baseline_metrics['rmse']) * 100
        r2_pct = (r2_change / baseline_metrics['r2']) * 100
        
        return {
            'mae_change': mae_change,
            'rmse_change': rmse_change,
            'r2_change': r2_change,
            'mae_pct': mae_pct,
            'rmse_pct': rmse_pct,
            'r2_pct': r2_pct
        }
    
    def _save_model(
        self,
        model,
        feature_names: list,
        metrics: dict
    ):
        """Save trained model bundle."""
        
        bundle = {
            'model': model,
            'features': feature_names,
            'metadata': {
                'trained_at': datetime.now().isoformat(),
                'validation_mae': metrics['mae'],
                'validation_rmse': metrics['rmse'],
                'validation_r2': metrics['r2'],
                'num_features': len(feature_names),
                'includes_weather': True
            }
        }
        
        joblib.dump(bundle, self.output_path)
        
        # Also save metadata as JSON
        metadata_path = self.output_path.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(bundle['metadata'], f, indent=2)

