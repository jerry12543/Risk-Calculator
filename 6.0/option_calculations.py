"""Binomial option pricing models, implied volatility solver, and delta calculations."""

import numpy as np
import pandas as pd
from scipy.stats import norm
from joblib import Parallel, delayed
from typing import Literal

from config import RiskConfig, DEFAULT_CONFIG


def bs_price(S0: float, K: float, T: float, r: float, sigma: float,
             q: float = 0.0, option_type: str = 'call') -> float:
    """Black-Scholes closed-form option price."""
    if T <= 0 or sigma <= 0:
        if option_type.lower() == 'call':
            return max(S0 * np.exp(-q * max(T, 0)) - K * np.exp(-r * max(T, 0)), 0.0)
        return max(K * np.exp(-r * max(T, 0)) - S0 * np.exp(-q * max(T, 0)), 0.0)
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type.lower() == 'call':
        return float(S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1))


def bs_vega(S0: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """Black-Scholes vega (sensitivity of price to volatility)."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return float(S0 * np.exp(-q * T) * np.sqrt(T) * norm.pdf(d1))


class binomial_model:
    """Binomial model for option pricing."""

    def __init__(self, S0: float, K: float, T: float, r: float, sigma: float, N: int,
                 q: float = 0.0, option_type: Literal['call', 'put'] = 'call', american: bool = True):
        if S0 <= 0:
            raise ValueError(f"S0 must be positive, got {S0}")
        if K <= 0:
            raise ValueError(f"K must be positive, got {K}")
        if T < 0:
            raise ValueError(f"T must be non-negative, got {T}")
        if sigma < 0:
            raise ValueError(f"sigma must be non-negative, got {sigma}")
        if N <= 0:
            raise ValueError(f"N must be positive, got {N}")

        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.q = q
        self.N = N
        self.sigma = sigma
        self.option_type = option_type
        self.american = american

    def vals(self):
        """Return dictionary of instance variables."""
        return self.__dict__

    @staticmethod
    def fromSeries(row, S0: float, r: float, N: int | None = None, q: float = 0.0,
                   cfg: RiskConfig | None = None, col_idx: dict | None = None):
        """Return a new binomial_model instance from a DataFrame row."""
        if cfg is None:
            cfg = DEFAULT_CONFIG
        n_steps = N if N is not None else cfg.n_steps
        if col_idx is None:
            strike = row['strike']
            tte_days = row['TTE (days)']
            opt_type = row['type']
        else:
            strike = row[col_idx['strike']]
            tte_days = row[col_idx['TTE (days)']]
            opt_type = row[col_idx['type']]
        return binomial_model(S0, strike, tte_days / 365.0, r, 1.0, n_steps, q, opt_type, True)

    def __set_vars__(self, method: Literal['CRR', 'JR', 'EQP', 'TRG']):
        """Set variables for the specified binomial method."""
        if self.T == 0:
            self.dt = 0.0
            self.u = self.d = 1.0
            self.pu = self.pd = 0.5
            return

        self.dt = self.T / self.N
        if method == 'CRR':
            self.u = np.exp(self.sigma * np.sqrt(self.dt))
            self.d = 1 / self.u
            self.pu = (np.exp((self.r - self.q) * self.dt) - self.d) / (self.u - self.d)
        else:
            nu = self.r - self.q - 0.5 * self.sigma ** 2
            if method == 'JR':
                self.u = np.exp(nu * self.dt + self.sigma * np.sqrt(self.dt))
                self.d = np.exp(nu * self.dt - self.sigma * np.sqrt(self.dt))
                self.pu = 0.5
            elif method == 'EQP':
                # Add tiny epsilon to avoid negative sqrt
                radical = max(4 * self.sigma ** 2 * self.dt - 3 * nu ** 2 * self.dt ** 2, 1e-12)
                self.dxu = 0.5 * nu * self.dt + 0.5 * np.sqrt(radical)
                self.dxd = 1.5 * nu * self.dt - 0.5 * np.sqrt(radical)
                self.pu = 0.5
            else:  # TRG
                self.dxu = np.sqrt(self.sigma ** 2 * self.dt + nu ** 2 * self.dt ** 2)
                self.dxd = -self.dxu
                if self.dxu == 0:
                    self.pu = 0.5
                else:
                    self.pu = 0.5 + 0.5 * nu * self.dt / self.dxu
        self.pd = 1 - self.pu

    def CRR(self):
        """Option value using Cox-Ross-Rubinstein method."""
        return round(self._compute_tree('CRR')[0], 2)

    def JR(self):
        """Option value using Jarrow-Rudd method."""
        return round(self._compute_tree('JR')[0], 2)

    def EQP(self):
        """Option value using Equal Probability method."""
        return round(self._compute_tree('EQP')[0], 2)

    def TRG(self):
        """Option value using Trigeorgis method."""
        return round(self._compute_tree('TRG')[0], 2)

    def _compute_tree(self, method: Literal['CRR', 'JR', 'EQP', 'TRG']):
        """Unified O(N) space backward induction for binomial tree."""
        self.__set_vars__(method)
        
        if self.T == 0:
            if self.option_type.lower() == 'call':
                val = max(self.S0 - self.K, 0.0)
                delta = 1.0 if self.S0 > self.K else 0.0
            else:
                val = max(self.K - self.S0, 0.0)
                delta = -1.0 if self.S0 < self.K else 0.0
            return val, delta

        disc = np.exp(-self.r * self.dt)
        is_call = (self.option_type.lower() == 'call')
        
        i = np.arange(self.N + 1)
        if method in ['EQP', 'TRG']:
            S_T = self.S0 * np.exp(self.N * self.dxd) * (np.exp(self.dxu - self.dxd) ** i)
        else:
            S_T = self.S0 * (self.u ** i) * (self.d ** (self.N - i))
            
        if is_call:
            V = np.maximum(S_T - self.K, 0.0)
        else:
            V = np.maximum(self.K - S_T, 0.0)
            
        if self.N == 1:
            delta = (V[1] - V[0]) / (S_T[1] - S_T[0])
        else:
            delta = 0.0
            
        for j in range(self.N - 1, -1, -1):
            V = disc * (self.pu * V[1:j+2] + self.pd * V[0:j+1])
            
            if self.american:
                if method in ['EQP', 'TRG']:
                    S_j = self.S0 * np.exp(j * self.dxd) * (np.exp(self.dxu - self.dxd) ** np.arange(j + 1))
                else:
                    S_j = self.S0 * (self.u ** np.arange(j + 1)) * (self.d ** (j - np.arange(j + 1)))
                
                if is_call:
                    V = np.maximum(V, S_j - self.K)
                else:
                    V = np.maximum(V, self.K - S_j)
                    
            if j == 1:
                if method in ['EQP', 'TRG']:
                    S_u = self.S0 * np.exp(self.dxd) * np.exp(self.dxu - self.dxd)
                    S_d = self.S0 * np.exp(self.dxd)
                else:
                    S_u = self.S0 * self.u
                    S_d = self.S0 * self.d
                delta = (V[1] - V[0]) / (S_u - S_d)
                
        return V[0], delta

    def calc_delta(self, method: Literal['CRR', 'JR', 'EQP', 'TRG'] = 'TRG'):
        """Return the delta of the option."""
        if self.T == 0:
            if self.option_type.lower() == 'call':
                return 1.0 if self.S0 > self.K else 0.0
            return -1.0 if self.S0 < self.K else 0.0

        if not self.american:
            # BSM closed-form delta (no tree needed)
            d1 = (np.log(self.S0 / self.K) + (self.r - self.q + 0.5 * self.sigma ** 2) * self.T) / (self.sigma * np.sqrt(self.T))
            if self.option_type.lower() == 'call':
                return np.exp(-self.q * self.T) * norm.cdf(d1)
            elif self.option_type.lower() == 'put':
                return np.exp(-self.q * self.T) * (norm.cdf(d1) - 1)
            raise ValueError('option type must be call or put!')

        # For American options, compute delta using the tree O(N) backward induction
        _, delta = self._compute_tree(method)
        return delta

    def DeltaToStrike(self, delta: float, tolerance: float = 1e-2):
        """Find the strike price corresponding to a target delta via binary search.

        For calls: delta decreases as K increases (high K = OTM = low delta).
        For puts: delta decreases (becomes more negative) as K increases.
        """
        # Bracket the strike: find [mini, maxi] that contains the target delta
        mini = self.S0 * 0.01
        maxi = self.S0 * 5.0

        self.K = mini
        delta_at_mini = self.calc_delta()
        self.K = maxi
        delta_at_maxi = self.calc_delta()

        # For calls: delta_at_mini > delta_at_maxi (delta decreases with K)
        # Binary search
        for _ in range(200):
            if maxi - mini <= tolerance:
                break
            mid = (mini + maxi) / 2
            self.K = mid
            current_delta = self.calc_delta()
            # For both calls and puts, delta decreases as K increases.
            if current_delta > delta:
                mini = mid
            else:
                maxi = mid

        self.K = (mini + maxi) / 2
        return self.K


class findIV:
    """Find the implied volatility of an option using Newton-Raphson on Black-Scholes.

    Uses closed-form BS price and vega for O(1) per iteration (typically 3-8
    iterations), replacing the previous binary-search-on-binomial-tree approach
    that required O(N^2) tree evaluation per iteration (~50 iterations).
    Falls back to bisection on BS if Newton-Raphson fails to converge.
    """

    def __init__(self, minimum, maximum, decimals, modelInstance=None):
        self.min = minimum
        self.max = maximum
        self.decimals = decimals
        self.model = modelInstance

    def findClosest(self, option_val):
        """Return the implied volatility closest to matching option_val.

        Uses Newton-Raphson with Brenner-Subrahmanyam initial guess,
        falling back to bisection on BS closed-form if NR doesn't converge.

        Returns np.nan if the solver cannot find a valid IV.
        """
        if option_val <= 0:
            return np.nan

        m = self.model
        S0, K, T, r = m.S0, m.K, m.T, m.r
        opt_type = m.option_type.lower()

        if T <= 0 or S0 <= 0 or K <= 0:
            return np.nan

        # Brenner-Subrahmanyam initial guess
        sigma = (option_val / S0) * np.sqrt(2 * np.pi / T)
        sigma = np.clip(sigma, self.min + 1e-6, self.max)

        # Newton-Raphson
        best_sigma, best_diff = -1.0, float('inf')
        for _ in range(50):
            price = bs_price(S0, K, T, r, sigma, m.q, opt_type)
            diff = price - option_val
            if abs(diff) < best_diff:
                best_sigma = sigma
                best_diff = abs(diff)
            if abs(diff) < 1e-8:
                break
            vega = bs_vega(S0, K, T, r, sigma, m.q)
            if vega < 1e-12:
                break  # vega too small, fall through to bisection
            sigma = sigma - diff / vega
            sigma = np.clip(sigma, self.min + 1e-8, self.max)
        else:
            # NR didn't converge tightly — try bisection fallback
            best_sigma, best_diff = self._bisection_fallback(
                S0, K, T, r, m.q, opt_type, option_val, best_sigma, best_diff
            )

        # If NR exited due to small vega, also try bisection
        if best_diff > 0.01:
            best_sigma, best_diff = self._bisection_fallback(
                S0, K, T, r, m.q, opt_type, option_val, best_sigma, best_diff
            )

        if best_sigma < 0:
            return np.nan
        return round(best_sigma, self.decimals)

    def _bisection_fallback(self, S0, K, T, r, q, opt_type, option_val,
                            best_sigma, best_diff):
        """Bisection on BS closed-form as a fallback."""
        lo, hi = self.min, self.max
        for _ in range(100):
            mid = (lo + hi) / 2
            price = bs_price(S0, K, T, r, mid, q, opt_type)
            diff = price - option_val
            if abs(diff) < best_diff:
                best_sigma = mid
                best_diff = abs(diff)
            if abs(diff) < 1e-8:
                break
            if diff > 0:
                hi = mid
            else:
                lo = mid
            if hi - lo < 1e-10:
                break
        return best_sigma, best_diff


class FromRow:
    """Compute IV and delta for a single option row."""

    def __init__(self, S0: float, r: float, q: float = 0.0,
                 N: int | None = None, minIV: float | None = None,
                 maxIV: float | None = None, IVPrecision: int | None = None,
                 cfg: RiskConfig | None = None, col_idx: dict | None = None):
        if cfg is None:
            cfg = DEFAULT_CONFIG
            
        self.N = N if N is not None else cfg.n_steps
        self.S0 = S0
        self.r = r
        self.q = q
        
        min_iv = minIV if minIV is not None else cfg.min_iv
        max_iv = maxIV if maxIV is not None else cfg.max_iv
        iv_prec = IVPrecision if IVPrecision is not None else cfg.iv_precision
        
        self.IVInstance = findIV(min_iv, max_iv, iv_prec)
        self.col_idx = col_idx

    def find(self, row):
        r = self.r
        if self.col_idx is not None and "r" in self.col_idx:
            r = row[self.col_idx["r"]]
        model = binomial_model.fromSeries(row, self.S0, r, self.N, self.q, col_idx=self.col_idx)
        self.IVInstance.model = model
        if self.col_idx is None:
            mid = row['mid']
        else:
            mid = row[self.col_idx['mid']]
        IV = self.IVInstance.findClosest(mid)
        model.sigma = IV
        # Keep delta consistent with BS-based IV (European delta)
        model.american = False
        return IV, round(model.calc_delta(), self.IVInstance.decimals)

    def process_row(self, row):
        result = self.find(row)
        return pd.Series(result, index=['IV', 'Delta'])


def fillDFIVDelta(options_data, S0: float, r: float, q: float = 0.0,
                  N: int | None = None, minIV: float | None = None,
                  maxIV: float | None = None, IVPrecision: int | None = None,
                  cfg: RiskConfig | None = None):
    """Compute IV and Delta for all rows in options_data using parallel processing."""
    if options_data is None or len(options_data) == 0:
        empty = options_data.copy() if options_data is not None else pd.DataFrame()
        empty["IV"] = pd.Series(dtype=float)
        empty["Delta"] = pd.Series(dtype=float)
        return empty
    col_idx = {col: i for i, col in enumerate(options_data.columns)}
    a = FromRow(S0=S0, r=r, q=q, N=N, minIV=minIV, maxIV=maxIV, IVPrecision=IVPrecision, cfg=cfg, col_idx=col_idx)
    rows = options_data.itertuples(index=False, name=None)
    try:
        results = Parallel(n_jobs=-1)(delayed(a.process_row)(row) for row in rows)
    except (PermissionError, NotImplementedError, OSError):
        # Some environments disallow process-based parallelism (e.g., sandboxed CI).
        results = [a.process_row(row) for row in rows]
    options_data[['IV', 'Delta']] = pd.DataFrame(results, index=options_data.index)
    return options_data
