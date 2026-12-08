"""
Configuration Page

Step 3 in the workflow - Configure forecast date and weather options.
"""

import sys
from pathlib import Path
import streamlit as st
from datetime import date, datetime, timedelta

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application.components.navigation import initialize_session_state, render_workflow_progress, mark_step_complete, can_proceed_to_step

# Page config
st.set_page_config(
    page_title="Configuration - BikeShare Demand Planner",
    page_icon="📄",
    layout="wide"
)


# Load custom CSS
css_path = Path(__file__).parent.parent / "styles" / "neubrutalism.css"
with open(css_path) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# Initialize session state
initialize_session_state()

# Check if can proceed
can_access, reason = can_proceed_to_step(3)
if not can_access:
    st.error(f"{reason}")
    st.stop()


# Set current workflow step
st.session_state['workflow_step'] = 3


# Render progress bar
render_workflow_progress()


# Main content
st.title("Forecast Configuration")

# Check selected model
selected_model = st.session_state.get('selected_model')
if not selected_model:
    st.error("No model selected. Please go back to Model Selection.")
    st.stop()

st.info(f"Selected Model: **{selected_model.upper()}**")

st.markdown("---")

# Configuration Form
st.markdown("## Configuration Options")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Forecast Date")
    
    # Date picker
    forecast_date = st.date_input(
        "Select the date for your 24-hour forecast:",
        value=date(2013, 1, 1),  # Day after dataset ends
        min_value=date(2013, 1, 1),
        max_value=date.today() + timedelta(days=30),
        help="The forecast will generate predictions for all 24 hours of this day (00:00-23:00)"
    )
    
    # Show day of week
    day_name = forecast_date.strftime("%A")
    st.caption(f"{day_name}, {forecast_date.strftime('%B %d, %Y')}")
    
    # Set start hour to 0 (midnight) - always generate full day
    start_hour = 0
    
    # Show forecast period
    start_datetime = datetime.combine(forecast_date, datetime.min.time())
    end_datetime = start_datetime + timedelta(hours=23)
    
    start_str = start_datetime.strftime('%Y-%m-%d %H:00')
    end_str = end_datetime.strftime('%Y-%m-%d %H:00')
    
    st.info(f"""
    **Forecast Period:**  
    {start_str} to {end_str}  
    (All 24 hours of the selected day)
    """)

with col2:
    st.markdown("### Weather Information")
    
    st.markdown("""
    Would you like to include weather data in your forecast?
    
    **Note:** Weather integration is currently under development (Phase 4).
    For now, forecasts use only historical bike demand patterns.
    """)
    
    use_weather = st.radio(
        "Include weather information?",
        options=["No - Use demand patterns only", "Yes - Include weather data (Coming Soon)"],
        index=0,
        disabled=True,  # Disabled until Phase 4
        help="Weather integration will be available after Phase 4 completion"
    )
    
    use_weather_bool = False  # Always False for Phase 3
    
    if use_weather_bool:
        st.warning("Weather integration coming in Phase 4")
    else:
        st.success("Using historical demand patterns only")

st.markdown("---")

# Data Availability Check
st.markdown("## Data Availability Check")

# Load historical data to check availability
try:
    from application.utils.forecasting import load_historical_data, get_forecaster
    
    history = load_historical_data()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Historical Records", f"{len(history):,}")
    
    with col2:
        st.metric("Data Start", history.index.min().strftime('%Y-%m-%d'))
    
    with col3:
        st.metric("Data End", history.index.max().strftime('%Y-%m-%d'))
    
    # Check if sufficient data exists for selected model
    forecaster = get_forecaster(selected_model, use_weather=False)
    forecaster.load_model()
    
    is_valid, message = forecaster.validate_history(history, start_datetime)
    
    if is_valid:
        st.success(f"{message}")
        can_forecast = True
    else:
        st.error(f"{message}")
        can_forecast = False
        
        st.warning("""
        **Historical Simulation Mode**
        
        The dataset ends on December 31, 2012. This forecast will be a historical
        simulation demonstrating how the model would have performed.
        
        For operational forecasts, actual demand data must be collected and added
        to the system using the "Enter Actuals" workflow.
        """)
        
        # Still allow forecast for demonstration
        can_forecast = True

except Exception as e:
    st.error(f"Error checking data availability: {e}")
    can_forecast = False

st.markdown("---")

# Save Configuration
if can_forecast:
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col2:
        if st.button("SAVE CONFIGURATION & CONTINUE", type="primary", use_container_width=True):
            # Save to session state
            st.session_state['forecast_date'] = forecast_date
            st.session_state['start_hour'] = start_hour
            st.session_state['start_datetime'] = start_datetime
            st.session_state['use_weather'] = use_weather_bool
            st.session_state['location'] = {
                'lat': 38.9072,  # Washington DC (default)
                'lon': -77.0369,
                'name': 'Washington, DC (Historical)',
                'method': 'default'
            }
            
            

# Mark step complete
            mark_step_complete(3)
            
            # Skip weather page (Phase 4) - go directly to forecast
            st.session_state['workflow_step'] = 5
            
            # Navigate to forecast page
            st.switch_page("pages/05_Forecast.py")

else:
    st.warning("Cannot proceed - please adjust configuration")


# Sidebar
with st.sidebar:
    st.markdown("### Configuration Summary")
    
    if 'forecast_date' in st.session_state:
        st.markdown(f"""
        **Model:** {selected_model.upper()}  
        **Date:** {st.session_state['forecast_date']}  
        **Hours:** All 24 hours (00:00-23:00)  
        **Weather:** {'Yes' if st.session_state.get('use_weather') else 'No'}
        """)
    
    st.markdown("---")
    
    st.markdown("""
    ### Tips
    
    - Choose a date after Dec 31, 2012
    - Forecasts generate all 24 hours automatically
    - Weather integration coming in Phase 4
    - Historical simulations help evaluate models
    """)

