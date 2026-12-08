"""
Model Selection Page

Step 2 in the workflow - User selects one of three forecasting models.
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application.components.navigation import initialize_session_state, render_workflow_progress, mark_step_complete
from application.components.model_cards import render_model_selection

# Page config
st.set_page_config(
    page_title="Model Selection - BikeShare Demand Planner",
    page_icon="🔧",
    layout="wide"
)

# Load custom CSS
css_path = Path(__file__).parent.parent / "styles" / "neubrutalism.css"
with open(css_path) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Initialize session state
initialize_session_state()

# Set current workflow step
st.session_state['workflow_step'] = 2

# Render progress bar
render_workflow_progress()

# Main content
st.title("Model Selection")

# Render model selection cards
selected_model = render_model_selection()

# Show selection status
if selected_model:
    st.success(f"**{selected_model.upper()}** model selected!")
    
    # Show model details
    with st.expander("About This Model"):
        if selected_model == 'sarima':
            st.markdown("""
            **SARIMA (Seasonal AutoRegressive Integrated Moving Average)**
            
            A statistical time-series model that captures:
            - **Trend** - Long-term increase or decrease in demand
            - **Seasonality** - Repeating patterns (daily, weekly)
            - **AutoRegression** - Dependence on previous observations
            
            **Strengths:**
            - Well-established statistical approach
            - Captures complex seasonal patterns
            - Provides prediction intervals
            
            **Limitations:**
            - Slower training and prediction
            - Assumes stationary after differencing
            - Univariate (doesn't use weather or other features)
            
            **Test Performance:**  
            MAE: 85.45 | RMSE: 127.83 | R²: 0.713
            """)
        
        elif selected_model == 'seasonal':
            st.markdown("""
            **Seasonal Naive (Two-Week Average)**
            
            A simple baseline that predicts demand by averaging:
            - Demand from **1 week ago** (same day, same hour)
            - Demand from **2 weeks ago** (same day, same hour)
            
            **Strengths:**
            - Simple and interpretable
            - Fast predictions
            - **Best MAE** among all models (55.61)
            - No training required
            
            **Limitations:**
            - Cannot adapt to new patterns
            - Requires 2 weeks of history
            - No trend detection
            
            **Test Performance:**  
            MAE: 55.61 | RMSE: 95.34 | R²: 0.840
            """)
        
        else:  # lightgbm
            st.markdown("""
            **LightGBM (Light Gradient Boosting Machine)**
            
            A machine learning model using 15 engineered features:
            - **Temporal:** hour, day of week, cyclic transformations
            - **Lag features:** demand 1h, 24h, 48h, 1 week, 2 weeks ago
            - **Rolling statistics:** 6h, 24h, 1-week means and std
            
            **Strengths:**
            - **Best RMSE** (89.54) and **R²** (0.859)
            - Captures complex non-linear patterns
            - Fast predictions after training
            - SHAP explainability available
            
            **Limitations:**
            - Requires feature engineering
            - Black-box compared to SARIMA
            - Standard version doesn't use weather
            
            **Test Performance:**  
            MAE: 55.62 | RMSE: 89.54 | R²: 0.859
            """)
    
    # Mark step complete
    mark_step_complete(2)
    
    # Navigation
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col2:
        if st.button("CONTINUE TO CONFIGURATION", type="primary", use_container_width=True):
            st.session_state['workflow_step'] = 3
            st.switch_page("pages/03_Configuration.py")

else:
    st.info("Please select a forecasting model to continue")

# Show comparison table
st.markdown("### Model Comparison")

comparison_df = pd.DataFrame({
    'Model': ['Seasonal Naive', 'LightGBM', 'SARIMA'],
    'Category': ['Baseline', 'Machine Learning', 'Statistical'],
    'MAE': [55.61, 55.62, 85.45],
    'RMSE': [95.34, 89.54, 127.83],
    'R² Score': [0.840, 0.859, 0.713],
    'Supports Weather': ['No', 'Yes*', 'No'],
    'Speed': ['Very Fast', 'Fast', 'Slow']
})

st.dataframe(
    comparison_df,
    use_container_width=True,
    hide_index=True
)

st.caption("*Weather support requires training weather-enhanced model (Phase 4)")
st.caption("Test metrics based on October 2012 holdout set")

# Sidebar
with st.sidebar:
    st.markdown("### Selection Guide")
    
    st.markdown("""
    **Choose SARIMA if:**
    - You want established statistical methods
    - Prediction intervals are important
    - You need explainable forecasts
    
    **Choose Seasonal Naive if:**
    - You want the simplest approach
    - Best MAE is your priority
    - Fast predictions are essential
    
    **Choose LightGBM if:**
    - You want best overall accuracy (R²)
    - Feature importance insights are valuable
    - You may add weather later
    """)

