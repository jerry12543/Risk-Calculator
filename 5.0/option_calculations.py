"""Binomial option pricing models, implied volatility solver, and delta calculations."""

import numpy as np
import pandas as pd
from scipy.stats import norm
from joblib import Parallel, delayed
from typing import Literal


class binomial_model:
    """Binomial model for option pricing."""

    def __init__(self, S0: float, K: float, T: float, r: float, sigma: float, N: int,
                 option_type: Literal['call', 'put'] = 'call', american: bool = True):
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.N = N
        self.sigma = sigma
        self.option_type = option_type
        self.american = american

    def vals(self):
        """Return dictionary of instance variables."""
        return self.__dict__

    @staticmethod
    def fromSeries(row, S0: float, r: float, N: int = 100):
        """Return a new binomial_model instance from a DataFrame row."""
        return binomial_model(S0, row['strike'], row['TTE (days)'] / 365, r, 1, N, row['type'], True)

    def __set_vars__(self, method: Literal['CRR', 'JR', 'EQP', 'TRG']):
        """Set variables for the specified binomial method."""
        self.dt = self.T / self.N
        if method == 'CRR':
            self.u = np.exp(self.sigma * np.sqrt(self.dt))
            self.d = 1 / self.u
            self.pu = (np.exp(self.r * self.dt) - self.d) / (self.u - self.d)
        else:
            nu = self.r - 0.5 * self.sigma ** 2
            if method == 'JR':
                self.u = np.exp(nu * self.dt + self.sigma * np.sqrt(self.dt))
                self.d = np.exp(nu * self.dt - self.sigma * np.sqrt(self.dt))
                self.pu = 0.5
            elif method == 'EQP':
                self.dxu = 0.5 * nu * self.dt + 0.5 * np.sqrt(4 * self.sigma ** 2 * self.dt - 3 * nu ** 2 * self.dt ** 2)
                self.dxd = 1.5 * nu * self.dt - 0.5 * np.sqrt(4 * self.sigma ** 2 * self.dt - 3 * nu ** 2 * self.dt ** 2)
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
        self.__set_vars__(method)
        if not self.american:
            # BSM closed-form delta (no tree needed)
            d1 = (np.log(self.S0 / self.K) + (self.r + 0.5 * self.sigma ** 2) * self.T) / (self.sigma * np.sqrt(self.T))
            if self.option_type.lower() == 'call':
                return norm.cdf(d1)
            elif self.option_type.lower() == 'put':
                return norm.cdf(d1) - 1
            raise Exception('option type must be call or put!')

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
    """Find the implied volatility of an option via binary search."""

    def __init__(self, minimum, maximum, decimals, modelInstance=None):
        self.min = minimum
        self.max = maximum
        self.decimals = decimals
        self.model = modelInstance

    def truncate(self, num):
        return int(num * 10 ** self.decimals) / 10 ** self.decimals

    def findClosest(self, option_val):
        """Return the implied volatility closest to matching option_val."""
        self.option_val = option_val
        if self.max == self.min:
            raise Exception('search space is 0')
        if self.decimals < 0:
            raise Exception("can't have negative decimal precision")
        self.best, self.bestdif = -1, float('inf')

        origmin = self.min
        origmax = self.max
        try:
            while True:
                self.update()
        except:
            self.min = origmin
            self.max = origmax
        return self.best

    def update(self):
        if self.min >= self.max:
            raise Exception('no search space remaining')
        mid = self.truncate((self.min + self.max) / 2)
        self.model.sigma = mid
        currdif = self.model.TRG() - self.option_val
        if abs(currdif) < self.bestdif:
            self.best = mid
            self.bestdif = abs(currdif)
        if currdif > 0:
            self.max = round(mid - (10 ** (-self.decimals)), self.decimals)
        elif currdif < 0:
            self.min = round(mid + (10 ** (-self.decimals)), self.decimals)
        else:
            raise Exception('found!')


class FromRow:
    """Compute IV and delta for a single option row."""

    def __init__(self, N, S0, r, minIV, maxIV, IVPrecision):
        self.N = N
        self.S0 = S0
        self.r = r
        self.IVInstance = findIV(minIV, maxIV, IVPrecision)

    def find(self, row):
        model = binomial_model.fromSeries(row, self.S0, self.r, self.N)
        self.IVInstance.model = model
        IV = self.IVInstance.findClosest(row['mid'])
        model.sigma = IV
        return IV, round(model.calc_delta(), self.IVInstance.decimals)

    def process_row(self, row):
        result = self.find(row)
        return pd.Series(result, index=['IV', 'Delta'])


def fillDFIVDelta(options_data, N, S0, r, minIV, maxIV, IVPrecision):
    """Compute IV and Delta for all rows in options_data using parallel processing."""
    a = FromRow(N=N, S0=S0, r=r, minIV=minIV, maxIV=maxIV, IVPrecision=IVPrecision)
    results = Parallel(n_jobs=-1)(delayed(a.process_row)(row) for _, row in options_data.iterrows())
    options_data[['IV', 'Delta']] = pd.DataFrame(results, index=options_data.index)
    return options_data
