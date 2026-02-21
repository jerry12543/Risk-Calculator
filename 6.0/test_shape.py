import stock_data_utils
import iv_surface
import plotly.graph_objects as go
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)

# 1. Fetch
S0 = stock_data_utils.fetch_stock_price('AAPL')
opt = stock_data_utils.fetch_options_data('AAPL', process=True)

# 2. Build Surface
d, t, v = iv_surface.build_iv_surface(opt, S0, 0.05)

print(f"d: {d.shape}, t: {t.shape}, v: {v.shape}")

# 3. Plot Raw
fig = go.Figure(data=[go.Surface(
    z=v,
    x=d,
    y=t
)])
fig.update_layout(title="Raw Test Plotly", scene=dict(
    xaxis_title="Delta",
    yaxis_title="TTE",
    zaxis_title="IV"
))
fig.write_image("test_plot_raw.png")

# 4. Plot Transposed
fig = go.Figure(data=[go.Surface(
    z=v.T,
    x=t,
    y=d
)])
fig.update_layout(title="Transposed Test Plotly", scene=dict(
    xaxis_title="TTE",
    yaxis_title="Delta",
    zaxis_title="IV"
))
fig.write_image("test_plot_transposed.png")

print("Saved test plots.")
