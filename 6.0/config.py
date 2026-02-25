"""Centralized configuration for Risk Calculator."""

from dataclasses import dataclass

@dataclass
class RiskConfig:
    """Configuration parameters for risk-neutral PDF synthesis pipeline."""
    # Data Pipeline
    cache_ttl_minutes: int = 60
    max_fetch_workers: int = 10
    enable_timing: bool = False

    # Binomial Tree Model
    n_steps: int = 100
    binomial_method: str = "TRG"

    # Implied Volatility Solver
    min_iv: float = 0.0
    max_iv: float = 5.0
    iv_precision: int = 4
    
    # Implied Volatility Surface Construction
    sg_window_iv: int = 11
    sg_polyorder_iv: int = 2
    n_delta_grid: int = 100
    n_tte_grid: int = 50

    # Breeden-Litzenberger PDF Extraction
    n_strike_grid: int = 500
    sg_window_pdf: int = 31
    sg_polyorder_pdf: int = 3

    # Copula Correlation
    n_copula_samples: int = 100_000
    n_copula_grid: int = 500
    copula_seed: int = 42

    # IV Surface Cache
    iv_cache_enabled: bool = True
    iv_cache_ttl_minutes: int = 120
    iv_cache_dir: str = "data/iv_cache"

    # Surface parallelism
    surface_max_workers: int = 4
    fast_surface: bool = True

DEFAULT_CONFIG = RiskConfig()
