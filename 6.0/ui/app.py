"""
Main entry point for the Risk Calculator Dash UI.
"""
import sys
import os
import dash
from dash import html, dcc, Input, Output, State
import dash_bootstrap_components as dbc

# Ensure the root of the 6.0 module is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ui.components.sidebar import render_sidebar, render_metrics_panel, render_timing_panel
from ui.components.charts import (
    create_pdf_chart, 
    create_simulation_chart, 
    create_iv_surface_chart,
    create_correlation_heatmap,
    create_pdf_surface_chart
)
from portfolio import analyze_portfolio, prefetch_iv_surfaces
from iv_surface import purge_iv_cache_for_symbol
from concurrent.futures import ThreadPoolExecutor

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Risk Calculator - Quantitative Terminal"

# Background executor for prefetch to avoid blocking UI callbacks
_PREFETCH_EXECUTOR = ThreadPoolExecutor(max_workers=2)

# Simple in-memory cache to avoid recompute on tab changes
_LAST_ANALYSIS = {"key": None, "result": None}

app.layout = dbc.Container(
    [
        dbc.Row(
            [
                dbc.Col(
                    render_sidebar(),
                    width=3,  # Adjusted to match the css styling balance
                    style={"padding": 0}
                ),
                dbc.Col(
                    html.Div(
                        [
                                dcc.Tabs(
                                    id="tabs",
                                    value="tab-pdf",
                                    className="custom-tabs-container",
                                    children=[
                                        dcc.Tab(label="PDF ANALYSIS", value="tab-pdf", className="custom-tab", selected_className="custom-tab--selected"),
                                        dcc.Tab(label="PDF SURFACE", value="tab-pdf-surface", className="custom-tab", selected_className="custom-tab--selected"),
                                        dcc.Tab(label="IV SURFACE", value="tab-iv", className="custom-tab", selected_className="custom-tab--selected"),
                                        dcc.Tab(label="RISK STATISTICS", value="tab-risk", className="custom-tab", selected_className="custom-tab--selected"),
                                        dcc.Tab(label="LIVE SIMULATION", value="tab-sim", className="custom-tab", selected_className="custom-tab--selected"),
                                    ]
                                ),
                            html.Div(id="tab-content", style={'marginTop': '20px'})
                        ],
                        className="content",
                    ),
                    width=9,
                    style={"padding": 0}
                ),
            ],
            className="g-0",
            style={"height": "100vh"}
        )
    ],
    fluid=True,
    style={"padding": "25px", "margin": 0, "backgroundColor": "#000", "height": "100vh", "boxSizing": "border-box"}
)

@app.callback(
    Output("tab-content", "children"),
    Output("metrics-container", "children"),
    Output("timing-container", "children"),
    Output("correlation-matrix-graph", "figure"),
    Input("analyze-btn", "n_clicks"),
    Input("tabs", "value"),
    State("portfolio-store", "data"),
    State("tte-slider", "value"),
    State("force-fetch-check", "value")
)
def update_dashboard(n_clicks, tab_value, rows, tte, force_fetch):
    # Try to parse the user portfolio dictionary
    positions = {}
    for row in (rows or []):
        symbol = row.get('Symbol')
        qty = row.get('Quantity')
        if symbol and str(symbol).strip() != "" and qty is not None and str(qty).strip() != "":
            try:
                positions[str(symbol).strip().upper()] = int(qty)
            except ValueError:
                pass
    
    if not positions:
        err = html.Div("PLEASE ADD AT LEAST ONE VALID SYMBOL AND QUANTITY.", style={'color': '#ff4444', 'fontFamily': 'JetBrains Mono'})
        fig = create_pdf_chart({})
        empty_corr = create_correlation_heatmap(None, None)
        return dcc.Graph(figure=fig, config={'displayModeBar': False}), err, render_timing_panel(None), empty_corr

    force = 'FORCE' in (force_fetch or [])
    surface_mode = tab_value in ("tab-iv", "tab-pdf-surface")

    try:
        results = analyze_portfolio(
            positions=positions,
            r=0.05,
            target_tte=float(tte) if not surface_mode else None,
            tte_range=(1.0, 90.0) if surface_mode else None,
            force_fetch=force,
            use_copula=True
        )
    except Exception as e:
        error_msg = f"CALCULATION ERROR: {str(e)}"
        err = html.Div(error_msg, style={'color': '#ff4444', 'fontFamily': 'JetBrains Mono', 'fontSize': '11px'})
        content = html.Div(
            [
                html.Div("ANALYSIS FAILED", style={'fontSize': '22px', 'letterSpacing': '2px', 'marginBottom': '10px'}),
                html.Div(error_msg, style={'color': '#ff4444', 'fontFamily': 'JetBrains Mono', 'fontSize': '12px'}),
                html.Div("Adjust symbols, disable force refresh, or retry with updated market data.", style={'color': '#888', 'marginTop': '14px', 'fontSize': '11px'}),
            ],
            style={
                'border': '1px solid #331111',
                'backgroundColor': '#0a0000',
                'padding': '18px',
                'fontFamily': 'JetBrains Mono',
                'color': '#ddd',
                'maxWidth': '900px'
            }
        )
        empty_corr = create_correlation_heatmap(None, None)
        return content, err, render_timing_panel(None), empty_corr

    # Render tab content
    if tab_value == "tab-pdf":
        fig = create_pdf_chart(results)
        content = dcc.Graph(figure=fig, config={'displayModeBar': False}, style={'height': '75vh'})
    elif tab_value == "tab-pdf-surface":
        tte_grid, pnl_grid, pdf_surface = results["portfolio_surface"]
        fig = create_pdf_surface_chart(pnl_grid, tte_grid, pdf_surface)
        content = dcc.Graph(figure=fig, config={'displayModeBar': False}, style={'height': '75vh'})
    elif tab_value == "tab-iv":
        symbol = list(positions.keys())[0]
        d_grid, t_grid, v_surf = results["iv_surfaces"][symbol]
        fig = create_iv_surface_chart(symbol, d_grid, t_grid, v_surf)
        content = dcc.Graph(figure=fig, config={'displayModeBar': False}, style={'height': '75vh'})
    elif tab_value == "tab-risk":
        fig = create_simulation_chart()
        content = dcc.Graph(figure=fig, config={'displayModeBar': False}, style={'height': '75vh'})
    else:
        fig = create_simulation_chart()
        content = dcc.Graph(figure=fig, config={'displayModeBar': False}, style={'height': '75vh'})
        
    # Render metrics cleanly
    if "statistics" in results and "portfolio" in results["statistics"]:
        metrics_html = render_metrics_panel(results["statistics"]["portfolio"])
    else:
        metrics_html = render_metrics_panel({
            "VaR_95": 0.0, "VaR_99": 0.0, "CVaR_95": 0.0,
            "mean": 0.0, "std": 0.0, "skew": 0.0, "kurtosis": 0.0
        })

    timing_html = render_timing_panel(results.get("timing"))
    
    # Process the correlation matrix cleanly for the sidebar
    active_symbols = list(positions.keys()) if 'correlation_matrix' in results and results['correlation_matrix'] is not None else None
    corr_fig = create_correlation_heatmap(results.get("correlation_matrix", None), active_symbols)
    
    return content, metrics_html, timing_html, corr_fig

# Update portfolio store (add/delete logic)
@app.callback(
    Output('portfolio-store', 'data'),
    [Input('add-asset-submit-btn', 'n_clicks'),
     Input({'type': 'delete-asset-btn', 'index': dash.dependencies.ALL}, 'n_clicks')],
    [State('add-symbol-input', 'value'),
     State('add-qty-input', 'value'),
     State('portfolio-store', 'data')]
)
def update_portfolio_store(add_clicks, delete_clicks, symbol, qty, current_data):
    ctx = dash.callback_context
    if not ctx.triggered:
        return current_data
    
    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
    current_data = current_data or []
    
    # Handle Add
    if trigger_id == 'add-asset-submit-btn':
        if symbol and str(symbol).strip() and qty is not None:
            new_sym = str(symbol).strip().upper()
            # If exists, update qty, else append
            existing = next((item for item in current_data if item['Symbol'] == new_sym), None)
            if existing:
                existing['Quantity'] = existing['Quantity'] + qty # allow additive
            else:
                current_data.append({'Symbol': new_sym, 'Quantity': qty})
                
    # Handle Delete
    elif 'delete-asset-btn' in trigger_id:
        import json
        delete_info = json.loads(trigger_id)
        symbol_to_delete = delete_info['index']
        current_data = [item for item in current_data if item['Symbol'] != symbol_to_delete]
        
    return current_data


@app.callback(
    Output("prefetch-status", "children"),
    Output("prefetch-symbols", "data"),
    Input("portfolio-store", "data"),
    State("prefetch-symbols", "data"),
    State("force-fetch-check", "value"),
)
def prefetch_on_portfolio_change(rows, prev_symbols, force_fetch):
    symbols = []
    for row in (rows or []):
        sym = row.get("Symbol")
        if sym and str(sym).strip():
            symbols.append(str(sym).strip().upper())

    prev = set(prev_symbols or [])
    curr = set(symbols)
    added = sorted(curr - prev)
    removed = sorted(prev - curr)
    force = "FORCE" in (force_fetch or [])

    for sym in removed:
        purge_iv_cache_for_symbol(sym)

    if added:
        _PREFETCH_EXECUTOR.submit(prefetch_iv_surfaces, added, 0.05, force, None, None, None)

    return f"prefetch: +{len(added)} -{len(removed)}", sorted(curr)

# Clear inputs after add
@app.callback(
    [Output('add-symbol-input', 'value'), Output('add-qty-input', 'value')],
    Input('add-asset-submit-btn', 'n_clicks'),
    prevent_initial_call=True
)
def clear_inputs(n_clicks):
    return "", ""

# Render the dynamic list
@app.callback(
    Output('portfolio-list-container', 'children'),
    Input('portfolio-store', 'data')
)
def render_portfolio_list(data):
    if not data:
        return html.Div("Empty Portfolio", style={'color': '#666', 'fontStyle': 'italic', 'fontSize': '11px'})
        
    pills = []
    for item in data:
        sym = item['Symbol']
        qty = item['Quantity']
        pills.append(
            html.Div(
                [
                    html.Span(f"{sym} | {qty}", style={'flexGrow': 1}),
                    html.Button(
                        "×", 
                        id={'type': 'delete-asset-btn', 'index': sym},
                        style={
                            'background': 'none', 'border': 'none', 'color': '#ff4444',
                            'cursor': 'pointer', 'fontSize': '14px', 'marginLeft': '10px',
                            'padding': '0 5px'
                        }
                    )
                ],
                style={
                    'display': 'flex', 'alignItems': 'center', 'backgroundColor': '#111',
                    'border': '1px solid #333', 'padding': '6px 10px', 'marginBottom': '6px',
                    'fontFamily': 'JetBrains Mono', 'fontSize': '11px', 'color': '#ccc',
                    'borderRadius': '3px'
                }
            )
        )
    return pills

if __name__ == "__main__":
    app.run(debug=True, port=8050)
