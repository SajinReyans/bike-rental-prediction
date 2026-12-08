"""
BikeShare Demand Planner - Main Dashboard

Multi-model hourly bike rental forecasting with weather integration 
and continuous learning capabilities.
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px

# Add project to path
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from application.components.navigation import initialize_session_state, render_workflow_progress
from application.utils.forecasting import load_historical_data

# Page config
st.set_page_config(
    page_title="BikeShare Demand Planner",
    page_icon="🚴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
css_path = Path(__file__).parent / "styles" / "neubrutalism.css"
with open(css_path) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Initialize session state
initialize_session_state()

# Set workflow step to 1 (Dashboard)
st.session_state['workflow_step'] = 1

# Main header
st.title("BikeShare Demand Planner")
st.markdown("### Multi-Model Forecasting & Weather-Aware Prediction Platform")

st.markdown("---")

# Render workflow progress
render_workflow_progress()

st.markdown("---")

# Project Overview
st.markdown("## Project Overview")

col1, col2, col3 = st.columns(3)

try:
    # Load historical data
    history = load_historical_data()
    db_manager = st.session_state.get('db_manager')
    
    with col1:
        st.metric(
            "Historical Records",
            f"{len(history):,}",
            help="Hourly observations from 2011-2012"
        )
    
    with col2:
        # Get operational actuals count
        if db_manager:
            actuals = db_manager.get_latest_actuals(limit=None)
            st.metric(
                "Operational Actuals",
                f"{len(actuals):,}",
                help="New observations collected through the app"
            )
        else:
            st.metric("Available Models", "3", help="SARIMA, Seasonal Naive, LightGBM")
    
    with col3:
        # Get forecast count
        if db_manager:
            forecasts = db_manager.get_all_forecasts(limit=None)
            st.metric(
                "Forecasts Generated",
                f"{len(forecasts):,}",
                help="Total forecasts created in the system"
            )
        else:
            st.metric("Forecast Horizon", "24 hours")

except Exception as e:
    st.error(f"Error loading data: {e}")

st.markdown("---")

# Features
st.markdown("## Key Features")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="model-card">
        <div class="model-card-category">THREE MODELS</div>
        <div class="model-card-header">Multi-Model Support</div>
        <div class="model-card-description">
            Choose from SARIMA, Seasonal Naive, or LightGBM. Each model uses 
            different approaches to forecast hourly bike demand.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="model-card">
        <div class="model-card-category">WEATHER-AWARE</div>
        <div class="model-card-header">Weather Integration</div>
        <div class="model-card-description">
            Optional weather data from Open-Meteo API. Weather-enhanced models 
            adapt to temperature, humidity, and precipitation.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="model-card">
        <div class="model-card-category">CONTINUOUS LEARNING</div>
        <div class="model-card-header">Daily Workflow</div>
        <div class="model-card-description">
            Enter actual demand, update historical data, and improve future 
            predictions through continuous feedback loops.
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Getting Started
st.markdown("## Getting Started")

st.info("""
**Complete Workflow:**

1. **Model Selection** - Choose your forecasting approach (SARIMA, Seasonal Naive, or LightGBM)
2. **Configuration** - Set forecast date and weather preferences
3. **Weather** (Optional) - Configure location and weather data
4. **Generate Forecast** - Create 24-hour hourly predictions
5. **Enter Actuals** - Input actual bike rentals after they occur
6. **Historical Data** - View all past forecasts and actuals
7. **Analytics** - Monitor model performance over time
8. **Explainability** - Understand feature importance (LightGBM only)
""")

col1, col2, col3 = st.columns([1, 1, 1])

with col2:
    if st.button("START NEW FORECAST", type="primary", use_container_width=True):
        st.switch_page("pages/02_Model_Selection.py")

st.markdown("---")

# System Information
st.markdown("## System Information")

try:
    history = load_historical_data()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Historical Dataset")
        st.markdown(f"""
        - **Period:** {history.index.min().strftime('%Y-%m-%d')} to {history.index.max().strftime('%Y-%m-%d')}
        - **Total Records:** {len(history):,} hourly observations
        - **Source:** Capital Bikeshare (Washington, DC)
        - **Coverage:** 2 years (2011-2012)
        """)
    
    with col2:
        st.markdown("### Available Models")
        st.markdown("""
        1. **SARIMA** - Statistical time-series (MAE: 85.45)
        2. **Seasonal Naive** - Two-week averaging (MAE: 55.61)
        3. **LightGBM** - Machine learning (MAE: 55.62, R²: 0.859)
        
        *Metrics from October 2012 test set*
        """)
    
    # Show recent demand trend
    st.markdown("### Recent Demand Trend (Last 7 Days)")
    
    recent = history.tail(24 * 7).reset_index()
    
    fig = px.line(
        recent,
        x="timestamp",
        y="cnt",
        title="Historical Hourly Bike Demand",
        labels={
            "timestamp": "Date and Time",
            "cnt": "Bike Rentals"
        }
    )
    
    fig.update_traces(line_color='#2196F3', line_width=2)
    fig.update_layout(
        height=400,
        plot_bgcolor='#FFFBEB',
        paper_bgcolor='white'
    )
    
    st.plotly_chart(fig, use_container_width=True)

except Exception as e:
    st.error(f"Could not load system information: {e}")

# Sidebar
with st.sidebar:
    st.markdown("## BikeShare Planner")
    st.markdown("---")
    
    st.markdown("### Quick Navigation")
    st.page_link("app.py", label="Dashboard", icon="🏠")
    st.page_link("pages/02_Model_Selection.py", label="Model Selection", icon="🔧")
    st.page_link("pages/03_Configuration.py", label="Configuration", icon="⚙️")
    st.page_link("pages/05_Forecast.py", label="Generate Forecast", icon="📊")
    
    st.markdown("---")
    
    st.markdown("### Current Status")
    
    selected_model = st.session_state.get('selected_model')
    if selected_model:
        st.success(f"Model: {selected_model.upper()}")
    else:
        st.info("No model selected")
    
    if st.session_state.get('forecast_ready'):
        st.success("Forecast ready")
    else:
        st.info("No forecast generated")
    
    st.markdown("---")
    
    st.caption("Version 1.0.0 | Phase 3")
    st.caption("© 2026 BikeShare Demand Planner")

