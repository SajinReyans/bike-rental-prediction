"""
Historical Data Viewer Page

View all past forecasts, actual observations, and historical trends.
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application.components.navigation import (
    initialize_session_state,
    mark_step_complete
)
from application.utils.forecasting import load_historical_data

# Page config
st.set_page_config(
    page_title="Historical Data - BikeShare Demand Planner",
    page_icon="📚",
    layout="wide"
)

# Load custom CSS
css_path = Path(__file__).parent.parent / "styles" / "neubrutalism.css"
with open(css_path) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Initialize session state
initialize_session_state()

# Main content
st.title("📚 Historical Data Viewer")
st.markdown("""
Browse all historical demand data, view past forecasts, and explore operational observations.
""")

st.markdown("---")

# Get database manager
db_manager = st.session_state.get('db_manager')
if not db_manager:
    st.error("Database manager not initialized. Please restart the application.")
    st.stop()

# Tabs for different data views
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Original Dataset",
    "🔮 Past Forecasts",
    "✅ Actual Observations",
    "🔄 Combined View"
])

# Tab 1: Original Dataset
with tab1:
    st.markdown("## Original Historical Dataset")
    st.info("""
**Capital Bikeshare Dataset (Washington, DC)**
- Period: January 2011 - December 2012
- Frequency: Hourly observations
- Total Records: 17,379
- Target: Total hourly bike rentals (cnt)
""")
    
    try:
        # Load original data
        history = load_historical_data()
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Records", f"{len(history):,}")
        with col2:
            st.metric("Start Date", history.index.min().strftime('%Y-%m-%d'))
        with col3:
            st.metric("End Date", history.index.max().strftime('%Y-%m-%d'))
        
        # Time range selector
        st.markdown("### Select Time Range")
        date_range = st.date_input(
            "Select date range:",
            value=(history.index.min().date(), history.index.max().date()),
            min_value=history.index.min().date(),
            max_value=history.index.max().date()
        )
        
        if len(date_range) == 2:
            start_date, end_date = date_range
            
            # Filter data
            mask = (history.index.date >= start_date) & (history.index.date <= end_date)
            filtered_history = history[mask]
            
            # Statistics
            st.markdown("### Statistics for Selected Range")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Mean Demand", f"{filtered_history['cnt'].mean():.1f}")
            with col2:
                st.metric("Max Demand", f"{filtered_history['cnt'].max():.0f}")
            with col3:
                st.metric("Min Demand", f"{filtered_history['cnt'].min():.0f}")
            with col4:
                st.metric("Std Dev", f"{filtered_history['cnt'].std():.1f}")
            
            # Visualization
            st.markdown("### Demand Trend")
            chart_data = filtered_history.reset_index()
            fig = px.line(
                chart_data,
                x='timestamp',
                y='cnt',
                title=f'Hourly Bike Demand: {start_date} to {end_date}',
                labels={'timestamp': 'Date and Time', 'cnt': 'Bike Rentals'}
            )
            fig.update_traces(line_color='#2196F3', line_width=2)
            fig.update_layout(
                height=500,
                plot_bgcolor='#FFFBEB',
                paper_bgcolor='white'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Data table
            with st.expander("📋 View Data Table"):
                display_df = chart_data.copy()
                display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M')
                display_df.columns = ['Timestamp', 'Bike Rentals']
                st.dataframe(display_df, use_container_width=True, hide_index=True, height=400)
            
            # Download
            csv = display_df.to_csv(index=False)
            st.download_button(
                "⬇️ Download Selected Data",
                data=csv,
                file_name=f"historical_demand_{start_date}_{end_date}.csv",
                mime="text/csv"
            )
    
    except Exception as e:
        st.error(f"Error loading historical data: {e}")

# Tab 2: Past Forecasts
with tab2:
    st.markdown("## Past Forecasts")
    
    try:
        forecasts = db_manager.get_all_forecasts()
        
        if len(forecasts) > 0:
            st.success(f"Found {len(forecasts)} forecast runs")
            
            # Display forecast list
            st.markdown("### Forecast History")
            display_forecasts = forecasts.copy()
            display_forecasts['start_time'] = display_forecasts['start_time'].dt.strftime('%Y-%m-%d %H:%M')
            display_forecasts['end_time'] = display_forecasts['end_time'].dt.strftime('%Y-%m-%d %H:%M')
            display_forecasts['forecast_created_at'] = display_forecasts['forecast_created_at'].dt.strftime('%Y-%m-%d %H:%M')
            
            # Format for display
            display_df = display_forecasts[[
                'forecast_created_at', 'model', 'start_time', 'end_time',
                'num_hours', 'used_weather', 'location_name'
            ]].copy()
            display_df.columns = [
                'Created At', 'Model', 'Start Time', 'End Time',
                'Hours', 'Weather', 'Location'
            ]
            display_df['Weather'] = display_df['Weather'].map({0: 'No', 1: 'Yes'})
            
            st.dataframe(display_df, use_container_width=True, hide_index=True)
            
            # Select forecast to view details
            st.markdown("### View Forecast Details")
            forecast_options = display_df.apply(
                lambda row: f"{row['Model'].upper()} - {row['Start Time']} ({row['Hours']}h)",
                axis=1
            ).tolist()
            
            selected_idx = st.selectbox(
                "Select forecast:",
                range(len(forecast_options)),
                format_func=lambda x: forecast_options[x]
            )
            
            selected_run_id = forecasts.iloc[selected_idx]['forecast_run_id']
            
            # Load forecast details
            forecast_details = db_manager.get_forecast_by_run_id(selected_run_id)
            
            # Display
            st.markdown(f"#### Forecast Run: `{selected_run_id[:16]}...`")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Model", forecast_details['model'].iloc[0].upper())
            with col2:
                st.metric("Hours", len(forecast_details))
            with col3:
                total_predicted = forecast_details['predicted_cnt'].sum()
                st.metric("Total Predicted", f"{total_predicted:,.0f}")
            with col4:
                avg_predicted = forecast_details['predicted_cnt'].mean()
                st.metric("Average", f"{avg_predicted:,.1f}")
            
            # Chart
            chart_data = forecast_details[['timestamp', 'predicted_cnt']].copy()
            fig = px.line(
                chart_data,
                x='timestamp',
                y='predicted_cnt',
                title='Forecast Predictions',
                labels={'timestamp': 'Time', 'predicted_cnt': 'Predicted Rentals'},
                markers=True
            )
            fig.update_traces(line_color='#2196F3', line_width=3)
            fig.update_layout(
                height=400,
                plot_bgcolor='#FFFBEB',
                paper_bgcolor='white'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Download
            csv = forecast_details[['timestamp', 'predicted_cnt']].to_csv(index=False)
            st.download_button(
                "⬇️ Download This Forecast",
                data=csv,
                file_name=f"forecast_{selected_run_id[:8]}.csv",
                mime="text/csv"
            )
        
        else:
            st.info("No forecasts yet. Generate your first forecast on the Model Selection page!")
    
    except Exception as e:
        st.error(f"Error loading forecasts: {e}")

# Tab 3: Actual Observations
with tab3:
    st.markdown("## Actual Observations")
    
    try:
        actuals = db_manager.get_latest_actuals(limit=None)
        
        if len(actuals) > 0:
            st.success(f"Found {len(actuals)} actual observations")
            
            # Statistics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Observations", len(actuals))
            with col2:
                st.metric("Mean Demand", f"{actuals['actual_cnt'].mean():.1f}")
            with col3:
                st.metric("Max Demand", f"{actuals['actual_cnt'].max():.0f}")
            with col4:
                latest_date = actuals['timestamp'].max()
                st.metric("Latest Date", latest_date.strftime('%Y-%m-%d'))
            
            # Chart
            st.markdown("### Actual Demand Over Time")
            chart_data = actuals.sort_values('timestamp')
            fig = px.line(
                chart_data,
                x='timestamp',
                y='actual_cnt',
                title='Actual Bike Demand',
                labels={'timestamp': 'Time', 'actual_cnt': 'Actual Rentals'},
                markers=True
            )
            fig.update_traces(line_color='#4CAF50', line_width=3)
            fig.update_layout(
                height=400,
                plot_bgcolor='#FFFBEB',
                paper_bgcolor='white'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Data table
            st.markdown("### Recent Observations")
            display_df = actuals.head(50).copy()
            display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M')
            display_df['collected_at'] = display_df['collected_at'].dt.strftime('%Y-%m-%d %H:%M')
            display_df = display_df[['timestamp', 'actual_cnt', 'source', 'collected_at']]
            display_df.columns = ['Timestamp', 'Actual Rentals', 'Source', 'Collected At']
            
            st.dataframe(display_df, use_container_width=True, hide_index=True)
            
            # Download
            csv = actuals.to_csv(index=False)
            st.download_button(
                "⬇️ Download All Actuals",
                data=csv,
                file_name="actual_observations.csv",
                mime="text/csv"
            )
        
        else:
            st.info("No actual observations yet. Enter actual demand after generating forecasts!")
    
    except Exception as e:
        st.error(f"Error loading actuals: {e}")

# Tab 4: Combined View
with tab4:
    st.markdown("## Combined Historical View")
    
    try:
        # Load all data
        original_history = load_historical_data()
        actuals = db_manager.get_all_actuals()
        
        # Combine
        if len(actuals) > 0:
            combined = pd.concat([original_history, actuals])
            combined = combined[~combined.index.duplicated(keep='last')]
            combined = combined.sort_index()
            
            st.success(f"Combined dataset: {len(combined):,} observations")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Original Records", len(original_history))
            with col2:
                st.metric("Operational Records", len(actuals))
            
            # Time range
            st.markdown("### Combined Demand Timeline")
            
            # Last 30 days or all data
            days_to_show = st.slider("Days to display:", 7, 90, 30)
            cutoff_date = combined.index.max() - pd.Timedelta(days=days_to_show)
            recent_data = combined[combined.index >= cutoff_date]
            
            if len(recent_data) > 0:
                chart_data = recent_data.reset_index()
                fig = px.line(
                    chart_data,
                    x='timestamp',
                    y='cnt',
                    title=f'Last {days_to_show} Days of Demand Data',
                    labels={'timestamp': 'Time', 'cnt': 'Bike Rentals'}
                )
                fig.update_traces(line_color='#2196F3', line_width=2)
                fig.update_layout(
                    height=500,
                    plot_bgcolor='#FFFBEB',
                    paper_bgcolor='white'
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No data in selected time range")
        
        else:
            st.info("Only original historical data available. Add operational observations to see combined view!")
    
    except Exception as e:
        st.error(f"Error creating combined view: {e}")

st.markdown("---")

# Navigation to next step
st.markdown("### 🔍 Ready to Understand Model Predictions?")
st.info("Explore how the model makes predictions and understand feature importance.")

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if st.button("🎯 Continue to Explainability", type="primary", use_container_width=True):
        st.session_state['workflow_step'] = 8
        mark_step_complete(8)
        st.switch_page("pages/08_Explainability.py")

# Sidebar
with st.sidebar:
    st.markdown("### Data Sources")
    st.markdown("""
**Original Dataset**
Capital Bikeshare 2011-2012
17,379 hourly observations

**Operational Data**
User-entered actual demand
Collected through the app

**Forecasts**
Generated predictions
Saved with metadata
""")
    
    st.markdown("---")
    
    st.markdown("""
### Tips
- Export data for external analysis
- Compare original vs operational
- Track data collection progress
- Identify gaps in observations
""")
