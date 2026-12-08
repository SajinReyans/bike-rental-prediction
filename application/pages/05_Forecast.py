"""
Forecast Generation Page

Step 5 in the workflow - Generate and display 24-hour demand predictions.
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application.components.navigation import (
    initialize_session_state,
    render_workflow_progress,
    mark_step_complete,
    can_proceed_to_step
)
from application.utils.forecasting import load_historical_data, get_forecaster, merge_with_operational_data

# Page config
st.set_page_config(
    page_title="Generate Forecast - BikeShare Demand Planner",
    page_icon="📊",
    layout="wide"
)

# Load custom CSS
css_path = Path(__file__).parent.parent / "styles" / "neubrutalism.css"
with open(css_path) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Initialize session state
initialize_session_state()

# Check if can proceed
can_access, reason = can_proceed_to_step(5)
if not can_access:
    st.error(f"{reason}")
    if st.button("Go Back to Configuration"):
        st.switch_page("pages/03_Configuration.py")
    st.stop()

# Set current workflow step
st.session_state['workflow_step'] = 5

# Render progress bar
render_workflow_progress()

# Main content
st.title("Generate 24-Hour Forecast")

# Display configuration summary
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Selected Model", st.session_state['selected_model'].upper())

with col2:
    forecast_date = st.session_state['forecast_date']
    st.metric("Forecast Date", forecast_date.strftime('%Y-%m-%d'))

with col3:
    st.metric("Weather", "No" if not st.session_state.get('use_weather') else "Yes")

st.markdown("---")

# Generate Forecast Button
if not st.session_state.get('forecast_ready', False):
    st.markdown("### Ready to Generate Forecast")
    
    st.info(f"""
    **Forecast Details:**
    - Model: {st.session_state['selected_model'].upper()}
    - Start: {st.session_state['start_datetime'].strftime('%Y-%m-%d %H:00')}
    - Duration: 24 hours
    - Using historical demand patterns from 2011-2012 data
    """)
    
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col2:
        if st.button("GENERATE 24-HOUR FORECAST", type="primary", use_container_width=True):
            with st.spinner("Loading historical data..."):
                # Load historical data
                history = load_historical_data()
                
                # Check for operational data and merge
                db_manager = st.session_state.get('db_manager')
                if db_manager is not None:
                    try:
                        operational_actuals = db_manager.get_all_actuals()
                        if not operational_actuals.empty:
                            history = merge_with_operational_data(history, operational_actuals)
                            st.info(f"Merged {len(operational_actuals)} operational observations")
                    except Exception as e:
                        st.warning(f"Could not load operational actuals: {e}")
                else:
                    st.warning("Database manager not initialized. Using historical data only.")
            
            with st.spinner(f"Loading {st.session_state['selected_model'].upper()} model..."):
                # Load forecaster
                forecaster = get_forecaster(
                    st.session_state['selected_model'],
                    use_weather=st.session_state.get('use_weather', False)
                )
                forecaster.load_model()
            
            with st.spinner("Generating predictions..."):
                # Generate forecast
                start_time = st.session_state['start_datetime']
                predictions = forecaster.forecast(
                    history=history,
                    start_time=start_time,
                    hours=24,
                    weather=None  # Phase 4
                )
                
                # Save to session state
                st.session_state['current_forecast'] = predictions
                st.session_state['forecast_ready'] = True
                
                # Save to database if available
                db_manager = st.session_state.get('db_manager')
                if db_manager is not None:
                    try:
                        metadata = {
                            'used_weather': st.session_state.get('use_weather', False),
                            'location': st.session_state.get('location')
                        }
                        
                        run_id = db_manager.save_forecast(
                            predictions,
                            st.session_state['selected_model'],
                            metadata
                        )
                        st.session_state['current_run_id'] = run_id
                    except Exception as e:
                        st.warning(f"Could not save forecast to database: {e}")
                        st.session_state['current_run_id'] = None
                else:
                    st.warning("Database manager not available. Forecast not saved to database.")
                    st.session_state['current_run_id'] = None
                
                st.success("Forecast generated successfully!")
                mark_step_complete(5)
                st.rerun()

else:
    # Display generated forecast
    predictions = st.session_state['current_forecast']
    
    st.success(f"Forecast generated using **{st.session_state['selected_model'].upper()}** model")
    
    # Summary Metrics
    st.markdown("### Summary Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    total_predicted = predictions['predicted_cnt'].sum()
    avg_predicted = predictions['predicted_cnt'].mean()
    max_predicted = predictions['predicted_cnt'].max()
    min_predicted = predictions['predicted_cnt'].min()
    
    with col1:
        st.metric("Total Predicted Rentals", f"{total_predicted:,.0f}")
    
    with col2:
        st.metric("Average per Hour", f"{avg_predicted:,.1f}")
    
    with col3:
        st.metric("Peak Hour Demand", f"{max_predicted:,.1f}")
    
    with col4:
        st.metric("Lowest Hour Demand", f"{min_predicted:,.1f}")
    
    # Find peak and lowest hours
    peak_hour = predictions.loc[predictions['predicted_cnt'].idxmax(), 'timestamp']
    lowest_hour = predictions.loc[predictions['predicted_cnt'].idxmin(), 'timestamp']
    
    col1, col2 = st.columns(2)
    with col1:
        st.caption(f"Peak: {peak_hour.strftime('%A, %H:00')}")
    with col2:
        st.caption(f"Lowest: {lowest_hour.strftime('%A, %H:00')}")
    
    st.markdown("---")
    
    # Visualization
    st.markdown("### Hourly Demand Forecast")
    
    # Create line chart
    fig = px.line(
        predictions,
        x='timestamp',
        y='predicted_cnt',
        title=f'24-Hour Bike Demand Forecast ({st.session_state["selected_model"].upper()})',
        labels={
            'timestamp': 'Date and Time',
            'predicted_cnt': 'Predicted Bike Rentals'
        },
        markers=True
    )
    
    fig.update_traces(
        line_color='#2196F3',
        line_width=3,
        marker=dict(size=8, color='#000000')
    )
    
    fig.update_layout(
        height=500,
        hovermode='x unified',
        plot_bgcolor='#FFFBEB',
        paper_bgcolor='white'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Data table
    with st.expander("View Complete Forecast Data"):
        display_df = predictions.copy()
        display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:00')
        display_df['predicted_cnt'] = display_df['predicted_cnt'].round(2)
        display_df['hour'] = range(1, 25)
        
        display_df = display_df[['hour', 'timestamp', 'predicted_cnt']]
        display_df.columns = ['Hour', 'Timestamp', 'Predicted Rentals']
        
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )
    
    st.markdown("---")
    
    # Download and Navigation
    col1, col2 = st.columns(2)
    
    with col1:
        # Download CSV
        csv_data = predictions.to_csv(index=False)
        st.download_button(
            label="Download Forecast as CSV",
            data=csv_data,
            file_name=f"forecast_{st.session_state['selected_model']}_{forecast_date.strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col2:
        # Navigate to Enter Actuals
        if st.button("CONTINUE TO ENTER ACTUALS", type="primary", use_container_width=True):
            st.session_state['workflow_step'] = 6
            st.switch_page("pages/06_Enter_Actuals.py")
    
    # Option to generate new forecast
    st.markdown("---")
    if st.button("Generate New Forecast", use_container_width=False):
        st.session_state['forecast_ready'] = False
        st.session_state['current_forecast'] = None
        st.rerun()

# Sidebar
with st.sidebar:
    st.markdown("### Forecast Info")
    
    if st.session_state.get('forecast_ready'):
        st.markdown(f"""
        **Status:** Complete  
        **Model:** {st.session_state['selected_model'].upper()}  
        **Hours:** 24  
        **Saved:** Yes (Run ID: {str(st.session_state.get('current_run_id', 'N/A'))[:8]}...)
        """)
    else:
        st.markdown("**Status:** Not yet generated")
    
    st.markdown("---")
    
    st.markdown("""
    ### Next Steps
    
    1. Review the forecast
    2. Download CSV if needed
    3. Enter actual demand values
    4. Compare predictions vs actuals
    5. Track model performance
    """)

