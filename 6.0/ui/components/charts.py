"""
Plotly charting components for the Dash UI.
"""
import plotly.graph_objects as go
import numpy as np

# Aesthetical constants for dark terminal theme
BG_COLOR = "#000000"
TEXT_COLOR = "#ffffff"
MUTED_TEXT_COLOR = "#666666"
GRID_COLOR = "#1a1a1a"
LINE_COLOR = "#ffffff"

def get_base_layout(title=""):
    """Returns a Plotly layout configured for the pure black terminal aesthetic."""
    return go.Layout(
        title={"text": title, "font": {"family": "JetBrains Mono, monospace", "size": 12, "color": MUTED_TEXT_COLOR}},
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        font={"family": "JetBrains Mono, monospace", "color": MUTED_TEXT_COLOR, "size": 11},
        xaxis={
            "showgrid": True, "gridcolor": GRID_COLOR, 
            "zeroline": True, "zerolinecolor": "#333",
            "tickfont": {"color": MUTED_TEXT_COLOR}
        },
        yaxis={
            "showgrid": True, "gridcolor": GRID_COLOR, 
            "zeroline": True, "zerolinecolor": "#333",
            "tickfont": {"color": MUTED_TEXT_COLOR}
        },
        margin={"l": 50, "r": 50, "t": 50, "b": 40},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.05, "xanchor": "right", "x": 1, "font": {"color": TEXT_COLOR}}
    )

def create_pdf_chart(results_dict):
    """
    Creates the main Probability Density Function chart for the portfolio P&L.
    Features VaR markings and a stark white contrast line.
    """
    if not results_dict or "portfolio_pdf" not in results_dict:
        return go.Figure(layout=get_base_layout("AWAITING DATA"))
        
    pnl_grid, pdf_values = results_dict["portfolio_pdf"]
    stats = results_dict["statistics"]["portfolio"]
    
    fig = go.Figure(layout=get_base_layout("PORTFOLIO P&L PROBABILITY DENSITY"))
    
    # Portfolio PDF line
    fig.add_trace(go.Scatter(
        x=pnl_grid, 
        y=pdf_values,
        mode="lines",
        name="Portfolio PDF",
        line=dict(color=LINE_COLOR, width=2),
        fill='tozeroy',
        fillcolor='rgba(255, 255, 255, 0.05)'
    ))
    
    # Add VaR 95% line
    var95 = stats["VaR_95"]
    cvar95 = stats["CVaR_95"]
    max_pdf = np.max(pdf_values) if len(pdf_values) > 0 else 1.0
    
    fig.add_shape(
        type="line",
        x0=-var95, y0=0,
        x1=-var95, y1=max_pdf * 0.4,
        line=dict(color="#ff4444", width=1.5, dash="dash")
    )
    
    fig.add_annotation(
        x=-var95, y=max_pdf * 0.45,
        text=f"VaR 95%: -${var95:,.0f}",
        showarrow=False,
        font=dict(color="#ff4444", size=10)
    )

    fig.update_layout(
        xaxis_title="PROFIT & LOSS ($)",
        yaxis_title="DENSITY",
        xaxis_tickprefix="$"
    )
    
    return fig

def create_simulation_chart():
    """
    Creates a simulated geometric Brownian motion path.
    Replicates the 'Live Simulation' jagged white line from the Medallion UI mockup.
    """
    np.random.seed(42)  # For deterministic aesthetic
    returns = np.random.normal(0.0006, 0.012, 1200)
    price_path = 100 * np.exp(np.cumsum(returns))
    
    fig = go.Figure(layout=get_base_layout("CUMULATIVE · LIVE SIMULATION"))
    
    fig.add_trace(go.Scatter(
        y=price_path,
        mode="lines",
        line=dict(color=LINE_COLOR, width=1.5),
        showlegend=False
    ))
    
    fig.update_layout(
        xaxis={"showgrid": False, "showticklabels": False, "zeroline": False},
        yaxis={"showgrid": False, "side": "right", "tickprefix": "$", "zeroline": False},
        plot_bgcolor="#000",
        paper_bgcolor="#000"
    )
    
    return fig
