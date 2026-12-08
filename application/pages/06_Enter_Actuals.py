"""
Enter Actuals Page

Step 6 in the workflow - Enter actual bike rentals for comparison with predictions.
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application.components.navigation import (
    initialize_session_state,
    render_workflow_progress,
    mark_step_complete,
    can_proceed_to_step
)

# Page config
st.set_page_config(
    page_title="Enter Actuals - BikeShare Demand Planner",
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
can_access, reason = can_proceed_to_step(6)
if not can_access:
    st.error(f"⚠️ {reason}")
    if st.button("← Go Back to Forecast"):
        st.switch_page("pages/05_Forecast.py")
    st.stop()

# Set current workflow step
st.session_state['workflow_step'] = 6

# Render progress bar
render_workflow_progress()

# Main content
st.title("📊 Enter Actual Bike Rentals")
st.info("""
After bike rentals occur, enter the actual number of bikes rented for each hour.
This data will be used to evaluate model performance and improve future predictions.
""")

st.markdown("---")

# Get forecast
forecast = st.session_state.get('current_forecast')
if forecast is None:
    st.error("No forecast found. Please generate a forecast first.")
    st.stop()

# Initialize actuals input in session state
if 'actuals_input' not in st.session_state:
    st.session_state['actuals_input'] = {}

# Data entry section
st.markdown("### Enter Actual Demand")
st.markdown("""
**Instructions:**
1. Enter the actual number of bikes rented for each hour
2. Values must be non-negative integers
3. Leave blank if data is not yet available
4. Click "Save Actuals" when complete
""")

# Create input form
with st.form("actuals_form"):
    # Create columns for input
    st.markdown("#### 24-Hour Actual Demand Entry")
    
    # Split into 3 columns of 8 rows each
    col1, col2, col3 = st.columns(3)
    
    actuals_data = []
    for enum_idx, (idx, row) in enumerate(forecast.iterrows()):
        timestamp = row['timestamp']
        predicted = row['predicted_cnt']
        
        # Determine which column using enumerate index
        col_idx = enum_idx % 3
        col = [col1, col2, col3][col_idx]
        
        with col:
            # Get existing value from session state
            existing_value = st.session_state['actuals_input'].get(str(timestamp), None)
            
            actual = st.number_input(
                f"{timestamp.strftime('%a %H:00')} - Pred: {predicted:.0f}",
                min_value=0,
                max_value=10000,
                value=existing_value if existing_value is not None else 0,
                step=1,
                key=f"actual_{enum_idx}",
                help=f"Predicted: {predicted:.1f} bikes"
            )
            
            actuals_data.append({
                'timestamp': timestamp,
                'predicted_cnt': predicted,
                'actual_cnt': actual if actual > 0 or existing_value is not None else None
            })
    
    st.markdown("---")
    
    # Form buttons
    col1, col2 = st.columns(2)
    with col1:
        submitted = st.form_submit_button(
            "💾 SAVE ACTUALS TO DATABASE",
            type="primary",
            use_container_width=True
        )
    with col2:
        cleared = st.form_submit_button(
            "🗑️ Clear All",
            use_container_width=True
        )

# Handle form submission
if submitted:
    # Create actuals DataFrame
    actuals_df = pd.DataFrame(actuals_data)
    
    # Filter out None values
    valid_actuals = actuals_df[actuals_df['actual_cnt'].notna()].copy()
    
    if len(valid_actuals) == 0:
        st.warning("⚠️ No actual values entered. Please enter at least one value.")
    else:
        # Calculate errors
        valid_actuals['error'] = valid_actuals['predicted_cnt'] - valid_actuals['actual_cnt']
        valid_actuals['absolute_error'] = valid_actuals['error'].abs()
        valid_actuals['percentage_error'] = (
            valid_actuals['absolute_error'] / valid_actuals['actual_cnt'] * 100
        ).replace([np.inf, -np.inf], np.nan)
        
        # Save to database
        db_manager = st.session_state.get('db_manager')
        
        try:
            # Save actuals
            save_df = valid_actuals[['timestamp', 'actual_cnt']].copy()
            db_manager.save_actuals(save_df, source='manual_entry')
            st.success(f"✅ Successfully saved {len(valid_actuals)} actual observations!")
            
            # Calculate and save performance metrics
            if len(valid_actuals) >= 3:  # Need at least 3 points for meaningful metrics
                run_id = st.session_state.get('current_run_id')
                if run_id:
                    performance = db_manager.calculate_and_save_performance(run_id)
                    if performance:
                        st.markdown("### Performance Metrics")
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("MAE", f"{performance['mae']:.2f}")
                        with col2:
                            st.metric("RMSE", f"{performance['rmse']:.2f}")
                        with col3:
                            if performance['r2'] is not None:
                                st.metric("R²", f"{performance['r2']:.3f}")
                        with col4:
                            if performance['mape'] is not None:
                                st.metric("MAPE", f"{performance['mape']:.1f}%")
            
            # Mark step complete
            mark_step_complete(6)
            
            # Clear actuals input
            st.session_state['actuals_input'] = {}
            
            # Set flag to show navigation prompt
            st.session_state['actuals_saved'] = True
            
        except Exception as e:
            st.error(f"Error saving actuals: {e}")

elif cleared:
    st.session_state['actuals_input'] = {}
    st.rerun()

# Navigation prompt after successful save
if st.session_state.get('actuals_saved', False):
    st.markdown("---")
    st.markdown("### 🎯 Next Steps")
    st.info("**Would you like to proceed to Historical Data?**")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Yes, Continue to Historical Data", type="primary", use_container_width=True):
            st.session_state['actuals_saved'] = False
            st.session_state['workflow_step'] = 7
            mark_step_complete(7)
            st.switch_page("pages/07_Historical_Data.py")
    
    with col2:
        if st.button("❌ No, Stay Here", use_container_width=True):
            st.session_state['actuals_saved'] = False
            st.rerun()

st.markdown("---")

# Show current progress
st.markdown("### Current Entry Status")
actuals_df = pd.DataFrame(actuals_data)
complete_count = actuals_df['actual_cnt'].notna().sum()
total_count = len(actuals_df)
progress = complete_count / total_count if total_count > 0 else 0

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Completed", f"{complete_count}/{total_count}")
with col2:
    st.metric("Progress", f"{progress*100:.0f}%")
with col3:
    st.metric("Remaining", f"{total_count - complete_count}")

# Show preview table
if complete_count > 0:
    st.markdown("### Preview: Predictions vs Actuals")
    preview_df = actuals_df[actuals_df['actual_cnt'].notna()].copy()
    preview_df['error'] = preview_df['predicted_cnt'] - preview_df['actual_cnt']
    preview_df['abs_error'] = preview_df['error'].abs()
    
    # Format for display
    display_df = preview_df[['timestamp', 'predicted_cnt', 'actual_cnt', 'error', 'abs_error']].copy()
    display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:00')
    display_df.columns = ['Timestamp', 'Predicted', 'Actual', 'Error', 'Abs Error']
    
    # Round numbers
    for col in ['Predicted', 'Error', 'Abs Error']:
        display_df[col] = display_df[col].round(2)
    
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

# Sidebar
with st.sidebar:
    st.markdown("### Entry Guide")
    st.markdown("""
**Tips:**
- Enter actual bike rentals after they occur
- Values must be non-negative integers
- Partial entry is allowed
- Data is saved to the database
- Used for performance tracking
- Improves future forecasts
""")
    
    st.markdown("---")
    
    st.markdown("### Data Quality")
    if complete_count == total_count:
        st.success("✅ All hours complete!")
    elif complete_count > 0:
        st.info(f"⏳ {complete_count}/{total_count} hours entered")
    else:
        st.warning("⚠️ No data entered yet")
