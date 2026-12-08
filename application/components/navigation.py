"""
Navigation and Workflow Management Component
"""

import streamlit as st
from pathlib import Path

WORKFLOW_STEPS = {
    1: "Dashboard",
    2: "Model Selection",
    3: "Configuration",
    4: "Weather",
    5: "Generate Forecast",
    6: "Enter Actuals",
    7: "Historical Data",
    8: "Explainability"
}

def render_workflow_progress():
    """Display workflow progress bar showing current step."""
    current_step = st.session_state.get('workflow_step', 1)
    completed_steps = st.session_state.get('completed_steps', [])
    
    # Create progress HTML
    steps_html = []
    for step_num in range(1, 9):  # Changed from 10 to 9
        if step_num in completed_steps:
            step_class = "complete"
        elif step_num == current_step:
            step_class = "current"
        else:
            step_class = ""
        
        steps_html.append(f'<div class="nb-progress-step {step_class}"></div>')
    
    progress_html = f"""
    <div class="nb-progress">
        {''.join(steps_html)}
    </div>
    <div class="nb-progress-label">
        Step {current_step}/8: {WORKFLOW_STEPS.get(current_step, 'Unknown')}
    </div>
    """
    
    st.markdown(progress_html, unsafe_allow_html=True)

def initialize_session_state():
    """Initialize all session state variables."""
    if 'workflow_step' not in st.session_state:
        st.session_state['workflow_step'] = 1
    
    if 'completed_steps' not in st.session_state:
        st.session_state['completed_steps'] = []
    
    if 'selected_model' not in st.session_state:
        st.session_state['selected_model'] = None
    
    if 'forecast_date' not in st.session_state:
        st.session_state['forecast_date'] = None
    
    if 'use_weather' not in st.session_state:
        st.session_state['use_weather'] = False
    
    if 'forecast_ready' not in st.session_state:
        st.session_state['forecast_ready'] = False
    
    # Initialize database manager
    if 'db_manager' not in st.session_state:
        try:
            from application.utils.data_manager import DataManager
            db_path = Path(__file__).parent.parent / "data" / "forecasts.db"
            st.session_state['db_manager'] = DataManager(str(db_path))
        except Exception as e:
            st.error(f"Failed to initialize database manager: {e}")
            st.session_state['db_manager'] = None

def mark_step_complete(step_number):
    """Mark a workflow step as completed."""
    if 'completed_steps' not in st.session_state:
        st.session_state['completed_steps'] = []
    
    if step_number not in st.session_state['completed_steps']:
        st.session_state['completed_steps'].append(step_number)

def can_proceed_to_step(step_number):
    """
    Check if user can proceed to a given step.
    Returns (bool, str) - whether can proceed and reason if not.
    """
    # Step 1 (Dashboard) is always accessible
    if step_number <= 1:
        return True, ""
    
    # Step 2 (Model Selection) is always accessible
    if step_number <= 2:
        return True, ""
    
    # Step 3+ requires model selection
    if step_number >= 3:
        if not st.session_state.get('selected_model'):
            return False, "Please select a model first (Step 2)"
    
    # Step 5+ (Forecast) requires configuration
    if step_number >= 5:
        if not st.session_state.get('forecast_date'):
            return False, "Please complete configuration first (Step 3)"
    
    # Step 6+ (Enter Actuals) requires forecast
    if step_number >= 6:
        if not st.session_state.get('forecast_ready'):
            return False, "Please generate a forecast first (Step 5)"
    
    return True, ""

