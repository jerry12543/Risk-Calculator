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
        
        dash_table.DataTable(
            id='portfolio-table',
            columns=[
                {"name": "SYMBOL", "id": "Symbol", "editable": True},
                {"name": "QTY", "id": "Quantity", "editable": True, "type": "numeric"}
            ],
            data=default_portfolio.to_dict('records'),
            editable=True,
            row_deletable=True,
            style_table={'minWidth': '100%', 'marginBottom': '10px'},
            style_cell={
                'backgroundColor': '#000',
                'color': '#fff',
                'border': '1px solid #222',
                'fontFamily': 'JetBrains Mono',
                'textAlign': 'left',
                'padding': '8px'
            },
            style_header={
                'backgroundColor': '#0a0a0a',
                'fontWeight': 'normal',
                'color': '#666',
                'border': '1px solid #222',
                'textTransform': 'uppercase',
                'fontSize': '11px',
                'letterSpacing': '1px'
            }
        ),
        
        html.Button("+ ADD ASSET", id='add-row-btn', style={'marginBottom': '20px', 'fontSize': '11px', 'width': '100%', 'display': 'block', 'boxSizing': 'border-box'}),
        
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
