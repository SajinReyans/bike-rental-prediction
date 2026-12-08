# 🚲 BikeShare Demand Planner

**Multi-Model Forecasting & Weather-Aware Prediction Platform**

A production-ready Streamlit application for hourly bike rental demand forecasting with three forecasting models, weather integration, and continuous learning capabilities.

---

## 🎯 Features

### Core Functionality
- **3 Forecasting Models**: SARIMA, Seasonal Naive, LightGBM
- **24-Hour Predictions**: Generate hourly forecasts
- **Weather Integration**: Optional Open-Meteo API integration
- **Actual Demand Collection**: Enter real observations
- **Performance Tracking**: MAE, RMSE, R², MAPE metrics
- **Continuous Learning**: Daily workflow with historical updates

### Technical Highlights
- **Neubrutalism Design**: Bold, modern UI with custom styling
- **SQLite Persistence**: Database for forecasts, actuals, performance
- **SHAP Explainability**: Feature importance for LightGBM
- **Interactive Charts**: Plotly visualizations
- **Multi-Page App**: 9-page workflow with state management
- **Responsive Design**: Works on desktop, tablet, mobile

---

## 📊 Models

### 1. SARIMA
- **Type**: Statistical Time-Series
- **Approach**: Seasonal AutoRegressive Integrated Moving Average
- **Test MAE**: 85.45
- **Features**: Captures trends, seasonality, autocorrelation
- **File Size**: 1.18 GB
- **Best For**: Statistical rigor, prediction intervals

### 2. Seasonal Naive
- **Type**: Baseline Forecasting
- **Approach**: Two-week seasonal averaging
- **Test MAE**: 55.61 ⭐ **Best MAE**
- **Features**: Averages lag_168 and lag_336
- **File Size**: Config only
- **Best For**: Simplicity, speed, interpretability

### 3. LightGBM
- **Type**: Machine Learning
- **Approach**: Gradient boosting with 15 features
- **Test MAE**: 55.62
- **Test RMSE**: 89.54 ⭐ **Best RMSE**
- **Test R²**: 0.859 ⭐ **Best R²**
- **Features**: Temporal + lag + rolling statistics
- **File Size**: 1.6 MB
- **Best For**: Overall accuracy, weather support

---

## 🚀 Quick Start

### Installation

```bash
# Clone or extract the project
cd bike_share_demand_planner

# Install dependencies
pip install -r requirements.txt
```

### Run Application

```bash
# Navigate to application directory
cd application

# Start Streamlit
streamlit run app.py

# Or with options
streamlit run app.py --server.port 8501
```

The app will open at `http://localhost:8501`

### Train Weather Model (Optional)

```bash
# From project root
python train_weather_model.py
```

This creates the weather-enhanced LightGBM model (~10-15 minutes).

---

## 📂 Project Structure

```
bike_share_demand_planner/
├── data/
│   └── hour.csv                    # Original dataset (2011-2012)
│
├── models/
│   ├── best_sarima_model.pkl       # SARIMA (1.18 GB)
│   ├── best_lightgbm_model.pkl     # LightGBM
│   ├── best_seasonal_config.json   # Seasonal Naive config
│   └── lightgbm_weather_model.pkl  # Weather-enhanced (after training)
│
├── application/
│   ├── app.py                      # Main dashboard
│   │
│   ├── styles/
│   │   └── neubrutalism.css        # Custom design system
│   │
│   ├── components/
│   │   ├── navigation.py           # Workflow management
│   │   └── model_cards.py          # Model selection UI
│   │
│   ├── pages/
│   │   ├── 02_🤖_Model_Selection.py
│   │   ├── 03_⚙️_Configuration.py
│   │   ├── 04_🌤️_Weather.py
│   │   ├── 05_📊_Forecast.py
│   │   ├── 06_✍️_Enter_Actuals.py
│   │   ├── 07_📚_Historical_Data.py
│   │   ├── 08_📈_Analytics.py
│   │   └── 09_🔍_Explainability.py
│   │
│   ├── utils/
│   │   ├── data_manager.py         # SQLite operations
│   │   ├── forecasting.py          # Model factory
│   │   ├── sarima_engine.py        # SARIMA forecaster
│   │   ├── seasonal_engine.py      # Seasonal Naive
│   │   ├── lightgbm_engine.py      # LightGBM forecaster
│   │   ├── weather_service.py      # Open-Meteo client
│   │   └── weather_model_trainer.py # Weather model training
│   │
│   └── data/
│       └── forecasts.db            # SQLite database
│
├── predictions/                    # Historical predictions
├── results/                        # Historical evaluation results
├── explainability/                 # SHAP analysis
├── requirements.txt
├── README.md
└── train_weather_model.py          # Weather model training script
```

---

## 🎨 User Workflow

### Complete Journey

1. **Dashboard** → Overview and quick start
2. **Model Selection** → Choose SARIMA, Seasonal, or LightGBM
3. **Configuration** → Set date, hour, weather preference
4. **Weather** (Optional) → Select location, view forecast
5. **Generate Forecast** → 24-hour predictions with charts
6. **Enter Actuals** → Input real bike rentals
7. **Historical Data** → View past forecasts and observations
8. **Analytics** → Track performance over time
9. **Explainability** → SHAP feature importance (LightGBM)

### Daily Cycle

```
Day 1: Select model → Generate forecast → Enter actuals → Save
Day 2: Use updated history → Generate next forecast → Enter actuals → Save
Day 3: Continue cycle...
```

Actual observations update the historical dataset, improving future predictions.

---

## 🌤️ Weather Integration

### Setup

Weather integration uses the **Open-Meteo API** (free, no key required).

### Features

- Current weather conditions
- 24-hour forecasts
- Historical weather (2011-2012)
- Location geocoding
- Database caching

### Variables

- Temperature (°C)
- Humidity (%)
- Wind Speed (km/h)
- Precipitation (mm)
- Weather Code (WMO)

### Train Weather Model

```bash
python train_weather_model.py
```

Creates `models/lightgbm_weather_model.pkl` with 21 features:
- 15 original features (temporal + lag + rolling)
- 6 weather features (temperature, humidity, windspeed, precipitation, temp², temp×humidity)

### Limitations

⚠️ The model is trained on **Washington, DC** demand patterns.  
Using weather from other locations does NOT make predictions valid for those cities.  
Demand depends on infrastructure, population, culture—not just weather.

---

## 📊 Database Schema

### Tables

**forecasts** - Generated predictions
- Columns: model, timestamp, predicted_cnt, weather data, location
- Indexed by: timestamp, run_id, model

**actuals** - User-entered observations
- Columns: timestamp, actual_cnt, collected_at, source
- Indexed by: timestamp

**performance** - Model evaluation metrics
- Columns: model, mae, rmse, r2, mape, evaluation_date
- Indexed by: model, date

**weather_cache** - Cached weather data
- Columns: latitude, longitude, timestamp, temperature, humidity, etc.
- Indexed by: location + timestamp

**system_metadata** - Application settings
- Key-value pairs for database version, data ranges, etc.

---

## 🧪 Testing

### Model Tests

```bash
# Test all three models
python test_models.py
```

Expected output:
```
SARIMA              : ✅ PASSED
Seasonal Naive      : ✅ PASSED
LightGBM            : ✅ PASSED
```

### Manual Testing Checklist

- [ ] Launch application
- [ ] Select each model
- [ ] Generate 24-hour forecast
- [ ] View charts and tables
- [ ] Download CSV
- [ ] Enter actual demand
- [ ] Check performance metrics
- [ ] View analytics
- [ ] Test weather page (if model trained)
- [ ] Verify database saves
- [ ] Test navigation between pages

---

## 🎨 Design System

### Neubrutalism Characteristics

- **Typography**: Space Grotesk (400, 700)
- **Borders**: 4px solid black
- **Shadows**: 6-8px hard offset
- **Corners**: Zero border radius (sharp rectangles)
- **Colors**: Yellow, Red, Blue, Black, Green, Orange
- **Background**: Paper (#FFFBEB)
- **Interactions**: Press-down button animations

### Accessibility

- ✅ WCAG AA contrast ratios
- ✅ Keyboard navigation
- ✅ Focus indicators
- ✅ Reduced motion support
- ✅ Screen reader compatible

---

## 📈 Performance

### Model Load Times
- SARIMA: ~3 seconds (1.18 GB)
- Seasonal Naive: Instant (config only)
- LightGBM: ~0.5 seconds (1.6 MB)

### Forecast Generation
- SARIMA: ~1 second (24 hours)
- Seasonal Naive: <0.1 seconds
- LightGBM: ~0.2 seconds

### Database Operations
- Save forecast: <100ms
- Save actuals: <50ms
- Calculate metrics: <30ms

---

## 🔧 Configuration

### Environment Variables (Optional)

```bash
# Default values shown
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_HEADLESS=false
DATABASE_PATH=application/data/forecasts.db
```

### Streamlit Config (Optional)

Create `.streamlit/config.toml`:

```toml
[theme]
base = "light"
primaryColor = "#2196F3"
backgroundColor = "#FFFBEB"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#000000"
font = "sans serif"

[server]
port = 8501
headless = false
```

---

## 📚 Data Sources

### Original Dataset

**Capital Bikeshare (Washington, DC)**
- Period: 2011-2012
- Frequency: Hourly
- Records: 17,379
- Source: UCI Machine Learning Repository
- License: Public domain

### Weather Data

**Open-Meteo**
- Provider: Open-Meteo.com
- API: Free tier (10,000 calls/day)
- Coverage: Global
- Resolution: Hourly
- License: CC BY 4.0

---

## 🐛 Troubleshooting

### "Module not found" error
```bash
pip install -r requirements.txt
```

### "SARIMA model failed to load"
- Ensure `statsmodels>=0.14.0` is installed
- Model requires ~1.2 GB memory
- Check file exists: `models/best_sarima_model.pkl`

### "Weather API request failed"
- Check internet connection
- Verify Open-Meteo is accessible
- May hit rate limit (10,000/day) - cached data will be used

### Database locked error
- Close other connections to `forecasts.db`
- Restart application
- Database backup available in `application/data/backups/`

### Application not starting
```bash
# Try with explicit Python path
python -m streamlit run app.py

# Or specify port
streamlit run app.py --server.port 8502
```

---

## 🚧 Known Limitations

1. **Data Freshness**: Original dataset ends December 31, 2012
   - Forecasts are historical simulations unless new actuals are added
   - Operational use requires continuous data collection

2. **Geographical Scope**: Model trained on Washington, DC
   - Weather from other locations doesn't guarantee accuracy elsewhere
   - Demand patterns vary by city

3. **SARIMA Performance**: Slower inference and larger file size
   - 1.18 GB model file
   - ~3 second load time
   - May not be suitable for resource-constrained environments

4. **Weather Model**: Requires one-time training
   - ~10-15 minute initial setup
   - Needs internet for historical weather fetch
   - Cached after first run

---

## 🔮 Future Enhancements

### Potential Additions

- [ ] Real-time data ingestion (APIs for live bike share systems)
- [ ] Multi-city support with location-specific models
- [ ] Automated model retraining
- [ ] Alert system for unusual demand patterns
- [ ] Mobile-optimized interface
- [ ] REST API for predictions
- [ ] Docker containerization
- [ ] Cloud deployment (AWS, Azure, GCP)
- [ ] User authentication and multi-tenancy
- [ ] Export to BI tools (Power BI, Tableau)

---

## 📄 License

This project uses public data from:
- Capital Bikeshare (Public domain)
- Open-Meteo (CC BY 4.0)

Application code: MIT License (or as specified by repository)

---

## 👥 Credits

### Technologies Used

- **Streamlit**: Web framework
- **LightGBM**: Gradient boosting
- **statsmodels**: SARIMA implementation
- **SHAP**: Model explainability
- **Plotly**: Interactive charts
- **pandas**: Data manipulation
- **NumPy**: Numerical computing
- **SQLite**: Database
- **Open-Meteo**: Weather API

### Dataset

Fanaee-T, Hadi, and Gama, Joao.  
*Event labeling combining ensemble detectors and background knowledge.*  
Progress in Artificial Intelligence (2013): pp. 1-15, Springer Berlin Heidelberg.

---

## 📞 Support

For issues, questions, or contributions:

1. Check troubleshooting section above
2. Review existing documentation
3. Test with `test_models.py`
4. Verify requirements are installed

---

## 🎉 Acknowledgments

Built as a comprehensive demonstration of:
- Multi-model forecasting systems
- Weather integration
- Continuous learning workflows
- Production-ready ML applications
- Modern web UI design (Neubrutalism)

---

**Version**: 1.0.0  
**Last Updated**: December 2026  
**Status**: Production Ready ✅
