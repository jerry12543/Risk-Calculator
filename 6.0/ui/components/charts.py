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

def create_iv_surface_chart(symbol, delta_grid, tte_grid, vol_surface):
    """
    Creates a 3D Plotly Surface representing the Implied Volatility
    matrix for a given symbol across TTE and Delta axes.
    """
    fig = go.Figure(layout=get_base_layout(f"{symbol} IMPLIED VOLATILITY SURFACE"))
    
    # Check if we have valid arrays
    if len(delta_grid) == 0 or len(tte_grid) == 0 or len(vol_surface) == 0:
        return go.Figure(layout=get_base_layout("AWAITING SURFACE DATA"))
        
    fig.add_trace(go.Surface(
        z=vol_surface.T,
        x=tte_grid,
        y=delta_grid,
        colorscale='Greys',
        showscale=False,
        contours={
            "z": {"show": True, "start": np.min(vol_surface), "end": np.max(vol_surface), "size": 0.05, "color": "white"}
        }
    ))
    
    # 3D Scene setup - Black axes
    fig.update_layout(
        scene=dict(
            xaxis=dict(title="TTE (Days)", backgroundcolor=BG_COLOR, gridcolor=GRID_COLOR, showbackground=True, zerolinecolor=GRID_COLOR),
            yaxis=dict(title="Delta", backgroundcolor=BG_COLOR, gridcolor=GRID_COLOR, showbackground=True, zerolinecolor=GRID_COLOR),
            zaxis=dict(title="Implied Volatility", backgroundcolor=BG_COLOR, gridcolor=GRID_COLOR, showbackground=True, zerolinecolor=GRID_COLOR, tickformat=".1%"),
            camera=dict(eye=dict(x=-1.5, y=-1.5, z=1.0))
        ),
        margin={"l": 0, "r": 0, "t": 40, "b": 0}
    )
    
    return fig

def create_pdf_surface_chart(pnl_grid, tte_grid, pdf_surface):
    """
    Creates a 3D Plotly Surface representing the Probability Density
    matrix for the whole portfolio across P&L and Time axes.
    """
    fig = go.Figure(layout=get_base_layout("PROBABILITY DENSITY SURFACE OVER TIME"))
    
    if len(pnl_grid) == 0 or len(tte_grid) == 0 or len(pdf_surface) == 0:
        return go.Figure(layout=get_base_layout("AWAITING PDF SURFACE DATA"))
        
    fig.add_trace(go.Surface(
        z=pdf_surface,
        x=pnl_grid,
        y=tte_grid,
        colorscale='Greys',
        showscale=False,
        contours={
            "z": {"show": True, "start": np.min(pdf_surface), "end": np.max(pdf_surface), "size": max(0.001, np.max(pdf_surface)/20), "color": "white"}
        }
    ))
    
    # 3D Scene setup - Black axes
    fig.update_layout(
        scene=dict(
            xaxis=dict(title="Profit & Loss ($)", backgroundcolor=BG_COLOR, gridcolor=GRID_COLOR, showbackground=True, zerolinecolor=GRID_COLOR),
            yaxis=dict(title="TTE (Days)", backgroundcolor=BG_COLOR, gridcolor=GRID_COLOR, showbackground=True, zerolinecolor=GRID_COLOR),
            zaxis=dict(title="Probability Density", backgroundcolor=BG_COLOR, gridcolor=GRID_COLOR, showbackground=True, zerolinecolor=GRID_COLOR),
            camera=dict(eye=dict(x=-1.5, y=-1.5, z=1.0))
        ),
        margin={"l": 0, "r": 0, "t": 40, "b": 0}
    )
    
    return fig

def create_correlation_heatmap(corr_matrix_data=None, symbols=None):
    """
    Creates a static NxN grayscale correlation matrix heatmap.
    Designed to fit inside the narrow sidebar.
    Expects a NumPy ndarray for corr_matrix_data and a list of symbols.
    """
    if corr_matrix_data is None or len(corr_matrix_data) == 0 or symbols is None or len(symbols) == 0:
        fig = go.Figure(layout=get_base_layout("AWAITING CORRELATION"))
        fig.update_layout(margin={"l": 20, "r": 20, "t": 30, "b": 20}, height=200)
        return fig
        
    labels = symbols
    z_values = corr_matrix_data
    
    # Text grid showing actual correlations, rounded to 2 decimals
    text_grid = [[f"{val:.2f}" for val in row] for row in z_values]

    fig = go.Figure(data=go.Heatmap(
        z=z_values,
        x=labels,
        y=labels,
        text=text_grid,
        texttemplate="%{text}",
        textfont={"color": TEXT_COLOR, "family": "JetBrains Mono", "size": 10},
        colorscale='Greys',
        zmin=-1.0,
        zmax=1.0,
        showscale=False,
        xgap=1,
        ygap=1
    ))
    
    fig.update_layout(
        title={"text": "ASSET CORRELATION MATRIX", "font": {"family": "JetBrains Mono, monospace", "size": 10, "color": MUTED_TEXT_COLOR}},
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        xaxis={"showgrid": False, "zeroline": False, "side": "bottom", "tickfont": {"color": MUTED_TEXT_COLOR, "size": 9}},
        yaxis={"showgrid": False, "zeroline": False, "autorange": "reversed", "tickfont": {"color": MUTED_TEXT_COLOR, "size": 9}},
        margin={"l": 30, "r": 10, "t": 30, "b": 20},
        height=220, # Fixed height to sit nicely in sidebar
    )
    
    return fig
