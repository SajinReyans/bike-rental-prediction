"""
Explainability Page - Natural Language Prediction Explanations

Understand WHY the model predicted specific bike rental demand using plain English.
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application.components.navigation import initialize_session_state

# Page config
st.set_page_config(
    page_title="Explainability - BikeShare Demand Planner",
    page_icon="🔍",
    layout="wide"
)

# Load custom CSS
css_path = Path(__file__).parent.parent / "styles" / "neubrutalism.css"
with open(css_path) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Initialize session state
initialize_session_state()

# Helper Functions
def translate_feature_name(feature):
    """Translate technical feature names to plain English."""
    translations = {
        'lag_1': 'demand 1 hour ago',
        'lag_24': 'demand 24 hours ago (yesterday same hour)',
        'lag_48': 'demand 2 days ago (same hour)',
        'lag_168': 'demand 1 week ago (same day and hour)',
        'lag_336': 'demand 2 weeks ago (same day and hour)',
        'hour': 'time of day',
        'hour_sin': 'daily cycle pattern',
        'hour_cos': 'daily cycle pattern',
        'day_of_week': 'day of the week',
        'rolling_mean_6': 'average demand over last 6 hours',
        'rolling_mean_24': 'average demand over last 24 hours',
        'rolling_mean_168': 'average demand over last week',
        'rolling_std_6': 'demand volatility (last 6 hours)',
        'rolling_std_24': 'demand volatility (last 24 hours)',
        'rolling_std_168': 'demand volatility (last week)',
        'temperature': 'temperature',
        'humidity': 'humidity',
        'windspeed': 'wind speed',
        'weather_code': 'weather condition'
    }
    return translations.get(feature, feature.replace('_', ' '))

def classify_demand_level(predicted, historical_mean, historical_std):
    """Classify demand as low, normal, high, or very high."""
    if predicted > historical_mean + 1.5 * historical_std:
        return "Very High", "⬆️⬆️"
    elif predicted > historical_mean + 0.5 * historical_std:
        return "High", "⬆️"
    elif predicted < historical_mean - 1.5 * historical_std:
        return "Very Low", "⬇️⬇️"
    elif predicted < historical_mean - 0.5 * historical_std:
        return "Low", "⬇️"
    else:
        return "Normal", "➡️"

def generate_lightgbm_explanation(predicted, timestamp, shap_contributions, feature_values, historical_stats):
    """Generate natural language explanation for LightGBM predictions."""
    
    # Sort contributions by absolute value
    sorted_contribs = sorted(shap_contributions.items(), key=lambda x: abs(x[1]), reverse=True)
    top_positive = [(f, v) for f, v in sorted_contribs if v > 0][:3]
    top_negative = [(f, v) for f, v in sorted_contribs if v < 0][:3]
    
    # Classify demand
    demand_level, emoji = classify_demand_level(
        predicted, 
        historical_stats.get('mean', predicted),
        historical_stats.get('std', 50)
    )
    
    # Build explanation
    explanation = []
    
    # Main statement
    if demand_level in ["High", "Very High"]:
        explanation.append(f"Demand is expected to be **{demand_level.lower()}** during this hour {emoji}.")
        explanation.append("Historical observations show that similar hours have experienced increased bicycle rentals.")
    elif demand_level in ["Low", "Very Low"]:
        explanation.append(f"Demand is expected to be **{demand_level.lower()}** during this hour {emoji}.")
        explanation.append("Historical patterns indicate reduced bicycle rental activity during comparable periods.")
    else:
        explanation.append(f"Demand is expected to be **{demand_level.lower()}** {emoji}, consistent with typical patterns.")
        explanation.append("This prediction aligns with historical demand for similar hours.")
    
    # Explain top contributors
    if top_positive:
        explanation.append("\n**Factors increasing demand:**")
        for feature, value in top_positive[:2]:
            fname = translate_feature_name(feature)
            if 'lag' in feature:
                lag_value = feature_values.get(feature, 0)
                explanation.append(f"- Recent {fname} was {lag_value:.0f} rentals, indicating elevated historical demand.")
            elif 'rolling_mean' in feature:
                explanation.append(f"- The {fname} shows consistently higher recent activity.")
            elif feature == 'hour':
                explanation.append(f"- This {fname} typically experiences increased rental demand.")
            else:
                explanation.append(f"- The {fname} pattern contributes to higher predictions.")
    
    if top_negative:
        explanation.append("\n**Factors decreasing demand:**")
        for feature, value in top_negative[:2]:
            fname = translate_feature_name(feature)
            if 'lag' in feature:
                lag_value = feature_values.get(feature, 0)
                explanation.append(f"- Previous {fname} was only {lag_value:.0f} rentals, suggesting lower baseline demand.")
            elif 'rolling_mean' in feature:
                explanation.append(f"- The {fname} indicates recent downward trends.")
            else:
                explanation.append(f"- The {fname} pattern moderates the prediction.")
    
    return "\n\n".join(explanation), top_positive + top_negative

def generate_sarima_explanation(predicted, timestamp, historical_stats):
    """Generate natural language explanation for SARIMA predictions."""
    
    hour = timestamp.hour
    day_name = timestamp.strftime('%A')
    
    demand_level, emoji = classify_demand_level(
        predicted,
        historical_stats.get('mean', predicted),
        historical_stats.get('std', 50)
    )
    
    explanation = []
    
    # Main statement
    explanation.append(f"The SARIMA model predicts **{demand_level.lower()} demand** {emoji} based on statistical time series patterns.")
    
    # Explain components
    explanation.append(f"\n**Why this prediction?**")
    explanation.append(f"- **Day and time pattern**: {day_name} at {hour:02d}:00 has specific historical rental patterns.")
    explanation.append(f"- **Weekly seasonality**: The model identifies repeating weekly cycles in bicycle demand.")
    explanation.append(f"- **Trend component**: Recent overall demand trends influence this forecast.")
    explanation.append(f"- **Autoregressive effects**: Previous hours' demand levels affect current predictions.")
    
    # Time-specific insights
    if 7 <= hour <= 9 or 17 <= hour <= 19:
        explanation.append(f"\nThis hour ({hour:02d}:00) is typically a **commute period**, which the seasonal pattern captures.")
    elif 10 <= hour <= 16:
        explanation.append(f"\nThis hour ({hour:02d}:00) falls during **midday hours**, with moderate recreational usage patterns.")
    elif hour < 6 or hour >= 22:
        explanation.append(f"\nThis hour ({hour:02d}:00) is an **off-peak period** with historically lower rental demand.")
    
    if day_name in ['Saturday', 'Sunday']:
        explanation.append(f"\nWeekend patterns ({day_name}) typically show different rental behavior compared to weekdays.")
    
    return "\n\n".join(explanation), [
        ('Weekly seasonal pattern', 'High importance'),
        ('Time of day effect', 'High importance'),
        ('Autoregressive trend', 'Medium importance'),
        ('Recent demand levels', 'Medium importance')
    ]

def generate_seasonal_naive_explanation(predicted, timestamp, historical_data):
    """Generate natural language explanation for Seasonal Naive predictions."""
    
    hour = timestamp.hour
    day_name = timestamp.strftime('%A')
    
    # Calculate what lag_168 and lag_336 would be
    lag_168_time = timestamp - pd.Timedelta(weeks=1)
    lag_336_time = timestamp - pd.Timedelta(weeks=2)
    
    demand_level, emoji = classify_demand_level(
        predicted,
        historical_data.get('mean', predicted),
        historical_data.get('std', 50)
    )
    
    explanation = []
    
    # Main statement
    explanation.append(f"The Seasonal Naive model predicts **{demand_level.lower()} demand** {emoji} using simple weekly pattern averaging.")
    
    explanation.append(f"\n**How this prediction works:**")
    explanation.append(f"- The model looks at demand from **1 week ago** ({lag_168_time.strftime('%A, %B %d at %H:00')})")
    explanation.append(f"- It also considers demand from **2 weeks ago** ({lag_336_time.strftime('%A, %B %d at %H:00')})")
    explanation.append(f"- The prediction is the **average** of these two historical observations")
    
    explanation.append(f"\n**Why this approach works:**")
    explanation.append(f"- Bicycle rental demand follows **strong weekly patterns** (commuting habits, weekend recreation)")
    explanation.append(f"- {day_name} at {hour:02d}:00 typically has consistent rental behavior week-to-week")
    explanation.append(f"- Averaging two weeks reduces the impact of one-time anomalies")
    
    # Time-specific insights
    if 7 <= hour <= 9 or 17 <= hour <= 19:
        explanation.append(f"\nCommute hours like {hour:02d}:00 show very regular weekly patterns, making this method reliable.")
    elif day_name in ['Saturday', 'Sunday']:
        explanation.append(f"\nWeekend patterns ({day_name}) are consistent, as people use bikes for recreation at similar times.")
    
    return "\n\n".join(explanation), [
        ('Demand 1 week ago (lag_168)', '50% weight'),
        ('Demand 2 weeks ago (lag_336)', '50% weight')
    ]

def detect_unusual_prediction(predicted, historical_data):
    """Detect if prediction is unusually high or low."""
    mean = historical_data.get('mean', predicted)
    std = historical_data.get('std', 50)
    
    z_score = abs((predicted - mean) / std) if std > 0 else 0
    
    is_unusual = z_score > 2.0
    is_high = predicted > mean
    
    if is_unusual:
        if is_high:
            severity = "considerably higher" if z_score > 2.5 else "notably higher"
            explanation = f"The predicted demand ({predicted:.0f} rentals) is **{severity}** than typical demand for comparable hours (average: {mean:.0f} rentals). "
            explanation += "Historical records indicate that this time period occasionally experiences peak demand. "
            explanation += "The model identifies patterns from past similar peaks to generate this elevated forecast."
        else:
            severity = "considerably lower" if z_score > 2.5 else "notably lower"
            explanation = f"The predicted demand ({predicted:.0f} rentals) is **{severity}** than typical demand for comparable hours (average: {mean:.0f} rentals). "
            explanation += "Historical patterns show reduced activity during certain periods. "
            explanation += "The model recognizes these low-demand patterns from past observations."
        
        return True, is_high, explanation
    
    return False, False, ""

# Main content
st.title("🔍 Why Did the Model Predict This?")
st.markdown("""
Understand your bike rental forecasts in plain English. No technical jargon, no complex charts – 
just clear explanations of what drives each prediction.
""")

st.markdown("---")

# Get model and forecast
selected_model = st.session_state.get('selected_model')
current_forecast = st.session_state.get('current_forecast')
db_manager = st.session_state.get('db_manager')

if not selected_model or current_forecast is None or len(current_forecast) == 0:
    st.info("""
    **No forecast available to explain.**
    
    Please complete the forecasting workflow:
    1. Select a model (Step 2)
    2. Generate a forecast (Step 5)
    3. Return here to understand the predictions
    """)
    st.stop()

# Load historical data for context
try:
    from application.utils.forecasting import load_historical_data
    historical_data = load_historical_data()
    historical_mean = historical_data['cnt'].mean()
    historical_std = historical_data['cnt'].std()
    historical_stats = {'mean': historical_mean, 'std': historical_std}
except Exception as e:
    historical_stats = {'mean': 189, 'std': 181}  # Fallback values

# Select forecast hour to explain
st.markdown("## 1️⃣ Select Forecast Hour to Explain")

forecast_options = []
for idx, row in current_forecast.iterrows():
    ts = row['timestamp']
    pred = row['predicted_cnt']
    forecast_options.append(f"{ts.strftime('%A, %B %d at %H:00')} — Predicted: {pred:.0f} rentals")

selected_idx = st.selectbox(
    "Choose a forecast hour:",
    range(len(forecast_options)),
    format_func=lambda x: forecast_options[x]
)

selected_row = current_forecast.iloc[selected_idx]
timestamp = selected_row['timestamp']
predicted = selected_row['predicted_cnt']

st.markdown("---")

# Prediction Summary Section
st.markdown("## 📊 Prediction Summary")

demand_level, emoji = classify_demand_level(predicted, historical_stats['mean'], historical_stats['std'])

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class="model-card">
        <div class="model-card-category">FORECAST TIME</div>
        <div class="model-card-header">{timestamp.strftime('%H:00')}</div>
        <div class="model-card-description">{timestamp.strftime('%A<br>%b %d, %Y')}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="model-card">
        <div class="model-card-category">PREDICTED RENTALS</div>
        <div class="model-card-header">{predicted:.0f}</div>
        <div class="model-card-description">bikes</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="model-card">
        <div class="model-card-category">DEMAND LEVEL</div>
        <div class="model-card-header">{demand_level}</div>
        <div class="model-card-description">{emoji}</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="model-card">
        <div class="model-card-category">MODEL USED</div>
        <div class="model-card-header">{selected_model.upper()}</div>
        <div class="model-card-description">forecasting</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Generate model-specific explanation
if selected_model in ['lightgbm', 'lightgbm_weather']:
    # Load SHAP data if available
    PROJECT_DIR = Path(__file__).resolve().parents[2]
    INDIVIDUAL_PATH = PROJECT_DIR / "explainability" / "individual_explanation.csv"
    
    if INDIVIDUAL_PATH.exists():
        try:
            individual_df = pd.read_csv(INDIVIDUAL_PATH)
            shap_contributions = dict(zip(individual_df['feature'], individual_df['shap_contribution']))
            feature_values = dict(zip(individual_df['feature'], individual_df['feature_value']))
            
            explanation_text, key_factors = generate_lightgbm_explanation(
                predicted, timestamp, shap_contributions, feature_values, historical_stats
            )
        except Exception as e:
            explanation_text = f"LightGBM prediction based on {len(current_forecast)} hours of learned patterns from historical data."
            key_factors = []
    else:
        explanation_text = f"LightGBM prediction based on machine learning patterns. Detailed feature explanations unavailable."
        key_factors = []

elif selected_model == 'sarima':
    explanation_text, key_factors = generate_sarima_explanation(predicted, timestamp, historical_stats)

elif selected_model == 'seasonal':
    explanation_text, key_factors = generate_seasonal_naive_explanation(predicted, timestamp, historical_stats)

else:
    explanation_text = "Explanation not available for this model type."
    key_factors = []

# Main explanation section
st.markdown(f"## 💬 Why Did the Model Predict {predicted:.0f} Rentals?")
st.markdown(explanation_text)

st.markdown("---")

# Key contributing factors
if key_factors:
    st.markdown("## 🔑 Main Influencing Factors")
    st.markdown("These are the primary factors that influenced this specific prediction:")
    
    for factor, importance in key_factors[:5]:
        if isinstance(importance, str):
            st.markdown(f"- **{translate_feature_name(factor) if not factor.endswith('pattern') else factor}**: {importance}")
        else:
            st.markdown(f"- **{translate_feature_name(factor)}**")

st.markdown("---")

# Unusual demand detection
st.markdown("## ⚠️ Unusual Demand Detection")

is_unusual, is_high, unusual_explanation = detect_unusual_prediction(predicted, historical_stats)

if is_unusual:
    if is_high:
        st.warning(f"**🔺 Unusually High Demand Detected**\n\n{unusual_explanation}")
    else:
        st.info(f"**🔻 Unusually Low Demand Detected**\n\n{unusual_explanation}")
else:
    st.success(f"""
    **✅ Normal Demand Pattern**
    
    The predicted demand ({predicted:.0f} rentals) falls within the normal range for comparable hours 
    (typical range: {historical_stats['mean']-historical_stats['std']:.0f} to {historical_stats['mean']+historical_stats['std']:.0f} rentals). 
    This is a routine forecast based on regular patterns.
    """)

st.markdown("---")

# Model trust section
st.markdown("## 🎯 Why Should You Trust This Model?")

# Try to load performance metrics
try:
    performance_history = db_manager.get_performance_history(model=selected_model)
    
    if len(performance_history) > 0:
        latest_perf = performance_history.iloc[-1]
        mae = latest_perf['mae']
        rmse = latest_perf['rmse']
        r2 = latest_perf.get('r2')
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Average Error (MAE)", f"{mae:.1f} bikes")
            st.caption("On average, predictions are off by this many rentals")
        
        with col2:
            st.metric("Root Mean Squared Error", f"{rmse:.1f}")
            st.caption("Larger errors are penalized more heavily")
        
        with col3:
            if r2 is not None and not pd.isna(r2):
                st.metric("R² Score", f"{r2:.3f}")
                st.caption("Proportion of variance explained (closer to 1 is better)")
            else:
                st.metric("Observations", f"{latest_perf.get('num_observations', 'N/A')}")
                st.caption("Based on this many actual vs predicted comparisons")
        
        st.markdown(f"""
        **What this means:**
        
        The {selected_model.upper()} model's predictions are typically within **±{mae:.0f} bikes** of actual demand.
        This performance is based on real historical comparisons between forecasts and actual rentals.
        """)
    else:
        st.info(f"""
        **Model Performance:**
        
        The {selected_model.upper()} model has been trained on historical bike rental data.
        Performance metrics will be available once you enter actual demand data for comparison.
        """)

except Exception as e:
    st.info(f"""
    **Model Selection:**
    
    You selected **{selected_model.upper()}** for forecasting. Each model has different strengths:
    
    - **LightGBM**: Machine learning approach, can learn complex patterns
    - **SARIMA**: Statistical time series model, good for trend and seasonality
    - **Seasonal Naive**: Simple and transparent, assumes weekly patterns repeat
    
    Enter actual demand data to see how well this model performs!
    """)

st.markdown("---")

# Actual vs Predicted comparison
st.markdown("## 📈 Prediction vs Actual Demand")

try:
    # Check if actuals exist for this timestamp
    actuals = db_manager.get_latest_actuals(limit=None)
    
    if len(actuals) > 0:
        # Check if we have actual for this specific timestamp
        matching_actual = actuals[actuals['timestamp'] == timestamp]
        
        if len(matching_actual) > 0:
            actual_value = matching_actual.iloc[0]['actual_cnt']
            error = predicted - actual_value
            abs_error = abs(error)
            pct_error = (abs_error / actual_value * 100) if actual_value > 0 else 0
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Predicted", f"{predicted:.0f} bikes")
            with col2:
                st.metric("Actual", f"{actual_value:.0f} bikes")
            with col3:
                st.metric("Error", f"{error:+.0f} bikes", 
                         delta=f"{pct_error:.1f}% off")
            
            if abs_error < mae * 0.5:
                st.success(f"""
                **✅ Excellent Prediction!**
                
                The model's prediction was very close to actual demand. The error of {abs_error:.0f} bikes
                is well below the typical error range.
                """)
            elif abs_error < mae:
                st.success(f"""
                **✅ Good Prediction**
                
                The prediction was within the normal error range. An error of {abs_error:.0f} bikes
                is typical for this model.
                """)
            elif error > 0:
                st.warning(f"""
                **⚠️ Overestimated Demand**
                
                The model predicted {abs_error:.0f} more bikes than were actually rented.
                Possible reasons:
                - Unusual circumstances reduced demand unexpectedly
                - Weather or events differed from historical patterns
                - Random day-to-day variation
                """)
            else:
                st.warning(f"""
                **⚠️ Underestimated Demand**
                
                The model predicted {abs_error:.0f} fewer bikes than were actually rented.
                Possible reasons:
                - Unexpected surge in demand
                - Favorable conditions not captured in historical patterns
                - Random day-to-day variation
                """)
        else:
            st.info("""
            **Actual demand not yet recorded**
            
            Enter actual rental data for this hour on the "Enter Actuals" page to see
            how well the prediction matched reality.
            """)
    else:
        st.info("""
        **No actual data available yet**
        
        After bike rentals occur, enter the actual demand on the "Enter Actuals" page.
        You'll then see a comparison between predicted and actual values here.
        """)

except Exception as e:
    st.info("Actual demand comparison will be available after you enter rental data.")

st.markdown("---")

# Optional: Technical details for advanced users
with st.expander("🔬 Advanced: Technical Details (Optional)"):
    st.markdown("""
    ### For Data Scientists and Advanced Users
    
    This section contains technical details about the model's inner workings.
    """)
    
    if selected_model in ['lightgbm', 'lightgbm_weather']:
        PROJECT_DIR = Path(__file__).resolve().parents[2]
        SHAP_PATH = PROJECT_DIR / "explainability" / "shap_feature_importance.csv"
        INDIVIDUAL_PATH = PROJECT_DIR / "explainability" / "individual_explanation.csv"
        
        if SHAP_PATH.exists() and INDIVIDUAL_PATH.exists():
            try:
                shap_df = pd.read_csv(SHAP_PATH)
                individual_df = pd.read_csv(INDIVIDUAL_PATH)
                
                st.markdown("#### SHAP Feature Importance")
                fig = px.bar(
                    shap_df.sort_values('mean_abs_shap', ascending=True),
                    x='mean_abs_shap',
                    y='feature',
                    orientation='h',
                    title='Mean Absolute SHAP Values',
                    labels={'mean_abs_shap': 'Mean |SHAP|', 'feature': 'Feature'}
                )
                fig.update_layout(height=400, plot_bgcolor='#FFFBEB', paper_bgcolor='white')
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("#### Individual Prediction SHAP Values")
                st.dataframe(individual_df, use_container_width=True, hide_index=True)
                
            except:
                st.warning("Technical details not available.")
        else:
            st.info("SHAP analysis files not found.")
    
    elif selected_model == 'sarima':
        st.markdown("""
        **SARIMA Model Components:**
        - AutoRegressive (AR): Uses previous time steps to predict current value
        - Integrated (I): Accounts for non-stationarity through differencing
        - Moving Average (MA): Models prediction errors
        - Seasonal (S): Captures weekly patterns with period=168 (hours in a week)
        
        Parameters are estimated using maximum likelihood estimation.
        """)
    
    elif selected_model == 'seasonal':
        st.markdown("""
        **Seasonal Naive Formula:**
        ```
        prediction(t) = (demand(t-168) + demand(t-336)) / 2
        ```
        
        Where:
        - t = current hour
        - t-168 = same hour, 1 week ago
        - t-336 = same hour, 2 weeks ago
        
        This is equivalent to a simple moving average with seasonal lags.
        """)

# Sidebar
with st.sidebar:
    st.markdown("### 💡 Understanding Predictions")
    st.markdown("""
    This page explains **why** the model 
    made its prediction, not just **what** 
    it predicted.
    
    **Key Questions Answered:**
    - Why this specific number?
    - Which patterns matter most?
    - Is this normal or unusual?
    - How reliable is the forecast?
    - How did it compare to reality?
    """)
    
    st.markdown("---")
    
    st.markdown(f"""
    ### 📊 Current Forecast
    
    **Model:** {selected_model.upper()}
    
    **Hours:** {len(current_forecast)}
    
    **Selected Hour:** {timestamp.strftime('%H:00')}
    
    **Prediction:** {predicted:.0f} bikes
    """)
    
    st.markdown("---")
    
    st.markdown("""
    ### 🎓 Demand Levels
    
    **Very High**: 1.5+ std above average
    
    **High**: 0.5-1.5 std above average
    
    **Normal**: Within ±0.5 std
    
    **Low**: 0.5-1.5 std below average
    
    **Very Low**: 1.5+ std below average
    """)
