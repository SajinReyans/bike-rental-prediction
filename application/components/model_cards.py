"""
Model Selection Cards Component

Creates interactive Neubrutalism-styled cards for model selection.
"""

import streamlit as st

def render_model_card(
    model_key: str,
    name: str,
    full_name: str,
    category: str,
    description: str,
    metrics: dict,
    is_selected: bool = False
) -> bool:
    """
    Render a single model selection card.
    
    Args:
        model_key: Unique key for this model ('sarima', 'seasonal', 'lightgbm')
        name: Short name displayed in header
        full_name: Full model name
        category: Model category (e.g., "Statistical Time-Series")
        description: Model description
        metrics: Dictionary of evaluation metrics
        is_selected: Whether this model is currently selected
    
    Returns:
        True if card was clicked/selected
    """
    # Determine selection class
    selected_class = "selected" if is_selected else ""
    
    # Create card HTML
    card_html = f"""
    <div class="model-card {selected_class}" id="{model_key}-card">
        <div class="model-card-category">{category}</div>
        <div class="model-card-header">{name}</div>
        <div class="model-card-description">
            {description}
        </div>
        <div class="model-card-metrics">
            <div class="model-metric">
                <div class="model-metric-label">MAE</div>
                <div class="model-metric-value">{metrics.get('mae', 'N/A')}</div>
            </div>
            <div class="model-metric">
                <div class="model-metric-label">RMSE</div>
                <div class="model-metric-value">{metrics.get('rmse', 'N/A')}</div>
            </div>
            <div class="model-metric">
                <div class="model-metric-label">R² Score</div>
                <div class="model-metric-value">{metrics.get('r2', 'N/A')}</div>
            </div>
        </div>
    </div>
    """
    
    st.markdown(card_html, unsafe_allow_html=True)
    
    # Create clickable button for selection
    button_key = f"select_{model_key}"
    if st.button(f"SELECT {name.upper()}", key=button_key, use_container_width=True):
        return True
    
    return False


def render_model_selection():
    """
    Render all model selection cards and handle selection logic.
    
    Returns:
        str: Selected model key ('sarima', 'seasonal', or 'lightgbm'), or None
    """
    # Get current selection from session state
    current_selection = st.session_state.get('selected_model', None)
    
    # Model definitions
    models = {
        'sarima': {
            'name': 'SARIMA',
            'full_name': 'Seasonal ARIMA',
            'category': 'STATISTICAL TIME-SERIES',
            'description': 'Classical statistical approach with seasonal decomposition. Captures trends, cycles, and seasonality through autoregressive and moving average components.',
            'metrics': {'mae': '85.45', 'rmse': '127.83', 'r2': '0.713'}
        },
        'seasonal': {
            'name': 'Seasonal Naive',
            'full_name': 'Two-Week Seasonal Average',
            'category': 'BASELINE MODEL',
            'description': 'Simple but effective baseline averaging demand from 1 and 2 weeks ago. Best MAE among all models. Fast and interpretable.',
            'metrics': {'mae': '55.61', 'rmse': '95.34', 'r2': '0.840'}
        },
        'lightgbm': {
            'name': 'LightGBM',
            'full_name': 'Light Gradient Boosting Machine',
            'category': 'MACHINE LEARNING',
            'description': 'Gradient boosting model with 15 engineered features including temporal patterns, lag features, and rolling statistics. Best R² score.',
            'metrics': {'mae': '55.62', 'rmse': '89.54', 'r2': '0.859'}
        }
    }
    
    # Render cards in columns
    cols = st.columns(3)
    
    for idx, (model_key, model_info) in enumerate(models.items()):
        with cols[idx]:
            is_selected = (current_selection == model_key)
            
            if render_model_card(
                model_key=model_key,
                name=model_info['name'],
                full_name=model_info['full_name'],
                category=model_info['category'],
                description=model_info['description'],
                metrics=model_info['metrics'],
                is_selected=is_selected
            ):
                # Model was clicked/selected
                st.session_state['selected_model'] = model_key
                st.rerun()
    
    return current_selection

