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

from ui.components.sidebar import render_sidebar, render_metrics_panel
from ui.components.charts import create_pdf_chart, create_simulation_chart
from portfolio import analyze_portfolio

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Risk Calculator - Quantitative Terminal"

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
    Input("analyze-btn", "n_clicks"),
    Input("tabs", "value"),
    State("portfolio-table", "data"),
    State("tte-slider", "value"),
    State("force-fetch-check", "value")
)
def update_dashboard(n_clicks, tab_value, rows, tte, force_fetch):
    # Try to parse the user portfolio dictionary
    positions = {}
    for row in rows:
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
        return dcc.Graph(figure=fig, config={'displayModeBar': False}), err

    force = 'FORCE' in force_fetch
    
    try:
        results = analyze_portfolio(
            positions=positions,
            r=0.05,
            target_tte=float(tte),
            force_fetch=force,
            use_copula=True
        )
    except Exception as e:
        err = html.Div(f"CALCULATION ERROR: {str(e)}", style={'color': '#ff4444', 'fontFamily': 'JetBrains Mono', 'fontSize': '11px'})
        return html.Div(), err

    # Render tab content
    if tab_value == "tab-pdf":
        fig = create_pdf_chart(results)
        content = dcc.Graph(figure=fig, config={'displayModeBar': False}, style={'height': '75vh'})
    else:
        fig = create_simulation_chart()
        content = dcc.Graph(figure=fig, config={'displayModeBar': False}, style={'height': '75vh'})
        
    # Render metrics cleanly
    metrics_html = render_metrics_panel(results["statistics"]["portfolio"])
    
    return content, metrics_html

# Client-side addition of new editable rows
@app.callback(
    Output('portfolio-table', 'data'),
    Input('add-row-btn', 'n_clicks'),
    State('portfolio-table', 'data'),
    State('portfolio-table', 'columns')
)
def add_row(n_clicks, rows, columns):
    if n_clicks is not None:
        rows.append({c['id']: '' for c in columns})
    return rows

if __name__ == "__main__":
    app.run(debug=True, port=8050)
