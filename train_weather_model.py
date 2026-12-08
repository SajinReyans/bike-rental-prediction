"""
Script to train weather-enhanced LightGBM model.

Run this ONCE to create the weather-enhanced model for Phase 4.
"""

import sys
from pathlib import Path

# Add application to path
sys.path.insert(0, str(Path(__file__).parent))

from application.utils.weather_service import WeatherService
from application.utils.weather_model_trainer import WeatherModelTrainer
from application.utils.data_manager import DataManager


def main():
    """Train weather-enhanced model."""
    
    print("\n" + "=" * 70)
    print("BIKESHARE DEMAND PLANNER - WEATHER MODEL TRAINING")
    print("=" * 70)
    
    # Paths
    project_dir = Path(__file__).parent
    data_path = project_dir / "data" / "hour.csv"
    model_output_path = project_dir / "models" / "lightgbm_weather_model.pkl"
    db_path = project_dir / "application" / "data" / "forecasts.db"
    
    # Initialize services
    print("\nInitializing services...")
    db_manager = DataManager(str(db_path))
    weather_service = WeatherService(cache_manager=db_manager)
    
    # Create trainer
    trainer = WeatherModelTrainer(
        historical_data_path=str(data_path),
        weather_service=weather_service,
        output_path=str(model_output_path)
    )
    
    # Train model
    try:
        results = trainer.train_weather_model(validation_months=1)
        
        print("\n" + "=" * 70)
        print("SUCCESS!")
        print("=" * 70)
        print(f"\nWeather-enhanced model saved to:")
        print(f"  {results['model_path']}")
        
        print(f"\nModel Performance:")
        print(f"  Validation MAE:  {results['metrics']['mae']:.2f}")
        print(f"  Validation RMSE: {results['metrics']['rmse']:.2f}")
        print(f"  Validation R²:   {results['metrics']['r2']:.3f}")
        
        print(f"\nImprovement vs Baseline:")
        print(f"  MAE:  {results['improvement']['mae_pct']:+.1f}%")
        print(f"  RMSE: {results['improvement']['rmse_pct']:+.1f}%")
        print(f"  R²:   {results['improvement']['r2_pct']:+.1f}%")
        
        print(f"\nFeatures: {len(results['features'])}")
        print(f"  Weather features: temperature, humidity, windspeed, precipitation, temp_squared, temp_humidity")
        
        print("\n✅ Weather-enhanced model is ready to use!")
        print("   You can now enable weather forecasting in the application.")
        
        return 0
    
    except Exception as e:
        print("\n" + "=" * 70)
        print("ERROR!")
        print("=" * 70)
        print(f"\n❌ Training failed: {e}")
        
        import traceback
        traceback.print_exc()
        
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
