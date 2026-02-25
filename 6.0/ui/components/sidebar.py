"""
Sidebar component for the Dash Risk Calculator UI.
"""
from dash import html, dcc, dash_table
import pandas as pd

# Default placeholder portfolio
default_portfolio = pd.DataFrame([
    {"Symbol": "AAPL", "Quantity": 100},
    {"Symbol": "MSFT", "Quantity": 50},
    {"Symbol": "TSLA", "Quantity": 10},
])

def render_sidebar():
    """Renders the left sidebar containing inputs and metrics."""
    return html.Div([
        html.H2("MEDALLION TERMINAL", style={'letterSpacing': '2px', 'marginBottom': '0px'}),
        html.H6("RISK CALCULATOR v6.0", style={'color': '#666', 'fontFamily': 'JetBrains Mono', 'fontSize': '11px', 'letterSpacing': '2px'}),
        
        html.Div("PORTFOLIO", className="section-label"),
        
        dcc.Store(id='portfolio-store', data=default_portfolio.to_dict('records')),
        dcc.Store(id='prefetch-symbols', data=[]),
        
        # Dynamic List Container
        html.Div(id='portfolio-list-container', style={'marginBottom': '10px'}),
        
        # Add Asset Form
        html.Div([
            dcc.Input(
                id='add-symbol-input', 
                type='text', 
                placeholder='SYMBOL', 
                style={
                    'flex': '2', 'backgroundColor': '#0a0a0a', 'color': '#fff', 
                    'border': '1px solid #222', 'padding': '8px', 
                    'fontFamily': 'JetBrains Mono', 'fontSize': '11px',
                    'marginRight': '5px', 'textTransform': 'uppercase'
                }
            ),
            dcc.Input(
                id='add-qty-input', 
                type='number', 
                placeholder='QTY', 
                style={
                    'flex': '1', 'backgroundColor': '#0a0a0a', 'color': '#fff', 
                    'border': '1px solid #222', 'padding': '8px', 
                    'fontFamily': 'JetBrains Mono', 'fontSize': '11px',
                    'marginRight': '5px'
                }
            ),
            html.Button(
                "+", 
                id='add-asset-submit-btn', 
                style={
                    'flex': '0 0 35px', 'backgroundColor': '#222', 'color': '#fff', 
                    'border': '1px solid #333', 'cursor': 'pointer',
                    'fontWeight': 'bold', 'fontSize': '14px', 'display': 'flex',
                    'alignItems': 'center', 'justifyContent': 'center', 'transition': '0.2s background'
                }
            )
        ], style={'display': 'flex', 'flexDirection': 'row', 'marginBottom': '25px', 'height': '35px'}),
        
        html.Div("CONTROLS", className="section-label"),
        
        html.Div([
            html.Div("TIME TO EXPIRATION (DAYS)", style={'color': '#555', 'fontSize': '10px', 'letterSpacing': '1px', 'marginBottom': '10px', 'fontFamily': 'JetBrains Mono'}),
            dcc.Slider(
                id='tte-slider',
                className='custom-slider',
                min=1,
                max=90,
                step=1,
                value=30,
                marks={1: {'label': '1D', 'style': {'color': '#555'}}, 
                       30: {'label': '30D', 'style': {'color': '#555'}}, 
                       60: {'label': '60D', 'style': {'color': '#555'}}, 
                       90: {'label': '90D', 'style': {'color': '#555'}}},
                tooltip={"placement": "bottom", "always_visible": True}
            )
        ], style={'marginBottom': '25px'}),
        
        html.Div([
            dcc.Checklist(
                id='force-fetch-check',
                options=[{'label': ' FORCE DATA REFRESH', 'value': 'FORCE'}],
                value=[],
                labelStyle={'color': '#555555', 'fontFamily': 'JetBrains Mono', 'fontSize': '11px', 'letterSpacing': '1px', 'cursor': 'pointer'},
                inputStyle={'marginRight': '8px', 'accentColor': '#ffffff'}
            )
        ], style={'marginBottom': '25px'}),
        
        # Injected Correlation Matrix Space
        dcc.Graph(
            id='correlation-matrix-graph',
            config={'displayModeBar': False},
            style={'marginBottom': '25px', 'border': '1px solid #1a1a1a'}
        ),

        html.Button("ANALYZE PORTFOLIO", id='analyze-btn', style={
            'backgroundColor': '#fff', 
            'color': '#000', 
            'fontWeight': 'bold', 
            'letterSpacing': '1px',
            'border': 'none',
            'padding': '12px'
        }),
        
        html.Div("KEY METRICS", className="section-label"),
        
        html.Div(id='metrics-container', children=[
            html.Div("Awaiting execution...", style={'color': '#333', 'fontStyle': 'italic', 'fontFamily': 'JetBrains Mono', 'fontSize': '12px'})
        ]),

        dcc.Loading(
            id="loading-metrics",
            type="dot",
            color="#fff",
            children=[html.Div(id="loading-output")]
        ),
        html.Div("TIMING", className="section-label"),
        html.Div(id='timing-container', children=[
            html.Div("Timing unavailable.", style={'color': '#333', 'fontStyle': 'italic', 'fontFamily': 'JetBrains Mono', 'fontSize': '12px'})
        ]),
        html.Div(
            id="prefetch-status",
            style={'color': '#555', 'fontFamily': 'JetBrains Mono', 'fontSize': '10px', 'marginTop': '8px'}
        )
    ])

def render_metrics_panel(results_dict):
    """Renders the HTML for the metrics panel given analysis results."""
    metrics = [
        ("VaR (95%)", f"${results_dict['VaR_95']:.2f}"),
        ("VaR (99%)", f"${results_dict['VaR_99']:.2f}"),
        ("CVaR (95%)", f"${results_dict['CVaR_95']:.2f}"),
        ("Mean Return", f"${results_dict['mean']:.2f}"),
        ("Volatility (Std)", f"${results_dict['std']:.2f}"),
        ("Skewness", f"{results_dict['skew']:.2f}"),
        ("Kurtosis", f"{results_dict['kurtosis']:.2f}"),
    ]
    
    components = []
    for label, val in metrics:
        components.append(
            html.Div([
                html.Span(label),
                html.Span(val, className='metric-value')
            ], className='metric-row')
        )
    return html.Div(components)


def render_timing_panel(timing_dict):
    """Render timing metrics."""
    if not timing_dict:
        return html.Div("Timing unavailable.", style={'color': '#333', 'fontStyle': 'italic', 'fontFamily': 'JetBrains Mono', 'fontSize': '12px'})

    def _flatten_timing(obj, prefix=""):
        if isinstance(obj, dict):
            for key, value in obj.items():
                next_prefix = f"{prefix}.{key}" if prefix else str(key)
                yield from _flatten_timing(value, next_prefix)
        else:
            yield prefix, obj

    components = []
    for label, value in _flatten_timing(timing_dict):
        try:
            rendered_value = f"{float(value):.3f}s"
        except (TypeError, ValueError):
            rendered_value = str(value)
        components.append(
            html.Div([html.Span(label), html.Span(rendered_value, className='metric-value')],
                     className='metric-row')
        )
    return html.Div(components)
