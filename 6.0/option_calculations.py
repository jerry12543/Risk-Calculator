"""Binomial option pricing models, implied volatility solver, and delta calculations."""

import numpy as np
import pandas as pd
from scipy.stats import norm
from joblib import Parallel, delayed
from typing import Literal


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
    def fromSeries(row, S0: float, r: float, N: int = 100, q: float = 0.0):
        """Return a new binomial_model instance from a DataFrame row."""
        return binomial_model(S0, row['strike'], row['TTE (days)'] / 365.0, r, 1.0, N, q, row['type'], True)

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
                self.pu = 0.5 + 0.5 * nu * self.dt / self.dxu
        self.pd = 1 - self.pu

    def CRR(self):
        """Option value using Cox-Ross-Rubinstein method."""
        self.__set_vars__('CRR')
        return self.option_value(self.default_stock_tree())

    def JR(self):
        """Option value using Jarrow-Rudd method."""
        self.__set_vars__('JR')
        return self.option_value(self.default_stock_tree())

    def EQP(self):
        """Option value using Equal Probability method."""
        self.__set_vars__('EQP')
        return self.option_value(self.log_stock_tree())

    def TRG(self):
        """Option value using Trigeorgis method."""
        self.__set_vars__('TRG')
        return self.option_value(self.log_stock_tree())

    def default_stock_tree(self):
        """Stock price tree (1D) for CRR and JR methods."""
        S = np.zeros((self.N + 1) * (self.N + 2) // 2)
        begin = 0
        for i in range(0, self.N + 1):
            S[begin: begin + i + 1] = self.S0 * self.u ** np.arange(0, i + 1, 1) * self.d ** np.arange(i, -1, -1)
            begin += i + 1
        return S

    def log_stock_tree(self):
        """Stock price tree (1D) for EQP and Trigeorgis methods."""
        S = np.zeros((self.N + 1) * (self.N + 2) // 2)
        begin = 0
        for i in range(0, self.N + 1):
            S[begin: begin + i + 1] = self.S0 * np.exp(i * self.dxd) * np.exp(self.dxu - self.dxd) ** np.arange(0, i + 1)
            begin += i + 1
        return S

    def option_tree(self, S):
        """Option price tree for American and European options."""
        disc = np.exp(-self.r * self.dt)
        opt_vals = np.zeros((self.N + 1) * (self.N + 2) // 2)
        if self.option_type.lower() == 'call':
            opt_vals = np.maximum(opt_vals, S - self.K)
        else:
            opt_vals = np.maximum(opt_vals, self.K - S)

        prevbegin = len(opt_vals) - self.N - 1
        if self.american:
            EV = np.zeros(self.N + 1)
            for i in range(self.N, 0, -1):
                EV[:i] = (opt_vals[prevbegin + 1: prevbegin + i + 1] * self.pu) + (opt_vals[prevbegin: prevbegin + i] * self.pd)
                begin = prevbegin - i
                opt_vals[begin: begin + i] = np.maximum(disc * EV[:i], opt_vals[begin: begin + i])
                prevbegin = begin
        else:
            C = opt_vals[prevbegin:]
            for i in np.arange(self.N, 0, -1):
                C = disc * (self.pu * C[1:i + 1] + self.pd * C[0:i])
            return C
        return opt_vals

    def option_value(self, S):
        """Return the value of the option based on the stock tree."""
        return round(self.option_tree(S)[0], 2)

    def calc_delta(self, method: Literal['CRR', 'JR', 'EQP', 'TRG'] = 'TRG'):
        """Return the delta of the option."""
        if self.T == 0:
            if self.option_type.lower() == 'call':
                return 1.0 if self.S0 > self.K else 0.0
            return -1.0 if self.S0 < self.K else 0.0

        self.__set_vars__(method)
        if not self.american:
            # BSM closed-form delta (no tree needed)
            d1 = (np.log(self.S0 / self.K) + (self.r - self.q + 0.5 * self.sigma ** 2) * self.T) / (self.sigma * np.sqrt(self.T))
            if self.option_type.lower() == 'call':
                return np.exp(-self.q * self.T) * norm.cdf(d1)
            elif self.option_type.lower() == 'put':
                return np.exp(-self.q * self.T) * (norm.cdf(d1) - 1)
            raise ValueError('option type must be call or put!')

        if method == 'TRG' or method == 'EQP':
            S = self.log_stock_tree()
        else:
            S = self.default_stock_tree()
        opt_vals = self.option_tree(S)
        return (opt_vals[2] - opt_vals[1]) / (S[2] - S[1])

    def DeltaToStrike(self, delta: float, tolerance: float = 1e-2):
        """Find the strike price corresponding to a target delta via binary search.

        For calls: delta decreases as K increases (high K = OTM = low delta).
        For puts: delta increases (becomes less negative) as K increases.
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
            # For calls: if current_delta > target, need higher K (less ITM)
            # For puts: if current_delta > target (less negative), need lower K
            if self.option_type.lower() == 'call':
                if current_delta > delta:
                    mini = mid
                else:
                    maxi = mid
            else:  # put
                if current_delta < delta:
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

        Returns -1.0 if the solver cannot find a valid IV.
        """
        if option_val <= 0:
            return -1.0

        m = self.model
        S0, K, T, r = m.S0, m.K, m.T, m.r
        opt_type = m.option_type.lower()

        if T <= 0 or S0 <= 0 or K <= 0:
            return -1.0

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
            return -1.0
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

    def __init__(self, N, S0, r, minIV, maxIV, IVPrecision, q=0.0):
        self.N = N
        self.S0 = S0
        self.r = r
        self.q = q
        self.IVInstance = findIV(minIV, maxIV, IVPrecision)

    def find(self, row):
        model = binomial_model.fromSeries(row, self.S0, self.r, self.N, self.q)
        self.IVInstance.model = model
        IV = self.IVInstance.findClosest(row['mid'])
        model.sigma = IV
        # Keep delta consistent with BS-based IV (European delta)
        model.american = False
        return IV, round(model.calc_delta(), self.IVInstance.decimals)

    def process_row(self, row):
        result = self.find(row)
        return pd.Series(result, index=['IV', 'Delta'])


def fillDFIVDelta(options_data, N, S0, r, minIV, maxIV, IVPrecision, q=0.0):
    """Compute IV and Delta for all rows in options_data using parallel processing."""
    a = FromRow(N=N, S0=S0, r=r, minIV=minIV, maxIV=maxIV, IVPrecision=IVPrecision, q=q)
    results = Parallel(n_jobs=-1)(delayed(a.process_row)(row) for _, row in options_data.iterrows())
    options_data[['IV', 'Delta']] = pd.DataFrame(results, index=options_data.index)
    return options_data
