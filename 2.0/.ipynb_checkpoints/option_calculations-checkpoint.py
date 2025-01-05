import numpy as np
import pandas as pd
from scipy.stats import norm
from joblib import Parallel, delayed
import math

class binomial_model:
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)
    def __init__(self, S0, K, T, r, sigma, N, option_type = 'call', american = True):
        self.S0, self.K, self.T, self.r, self.N, self.sigma, self.option_type, self.american = S0, K, T, r, N, sigma, option_type, american
    
    # returns specified values
    def vals(self):
        return self.__dict__
    
    # returns a new binomial_model instance with values specified by series
    @staticmethod
    def fromSeries(row, S0, N = 100):
        return binomial_model(S0, row['strike'], row['TTE (days)']/365, 0.0543, 1, N, row['type'], True)

    def __set_vars__ (self, method):
        # delta t of each step
        self.dt = self.T/self.N
        if method == "CRR":
            self.u = np.exp(self.sigma * np.sqrt(self.dt))
            self.d = 1/self.u
            self.pu = (np.exp(self.r*self.dt)-self.d)/(self.u-self.d)
        else:
            nu = self.r-0.5*self.sigma**2
            if method == "JR":
                self.u = np.exp(nu*self.dt + self.sigma*np.sqrt(self.dt))
                self.d = np.exp(nu*self.dt - self.sigma*np.sqrt(self.dt))
                self.pu = 0.5
            elif method == "EQP":
                self.dxu = 0.5*nu*self.dt + 0.5*np.sqrt(4*self.sigma**2 * self.dt - 3*nu**2*self.dt**2)
                self.dxd = 1.5*nu*self.dt - 0.5*np.sqrt(4*self.sigma**2 * self.dt - 3*nu**2*self.dt**2)
                self.pu = 0.5
            elif method == "TRG":
                self.dxu = np.sqrt(self.sigma**2 * self.dt + nu**2 * self.dt**2)
                self.dxd = -self.dxu
                self.pu = 0.5 + 0.5*nu*self.dt/self.dxu
            else:
                raise Exception("Method {} is not valid.".format(method))
        # set down probability such that pd + pu = 1
        self.pd = 1-self.pu
    
    # Cox, Ross, and Rubinstein
    def CRR(self):
        self.__set_vars__("CRR")
        return self.option_value(self.default_stock_tree())
    # Jarrow and Rudd
    def JR (self):
        self.__set_vars__("JR")
        return self.option_value(self.default_stock_tree())
    def EQP(self):
        self.__set_vars__("EQP")
        return self.option_value(self.log_stock_tree())
    def TRG (self):
        self.__set_vars__("TRG")
        return self.option_value(self.log_stock_tree())
    
    # Calculates stock price tree (in 1D) for CRR and JR methods
    # S_1 = u * S_0 or d * S_0
    def default_stock_tree(self):
        S = np.zeros((self.N+1) * (self.N+2) // 2)
        begin = 0
        # fill out tree
        for i in range(0, self.N+1):
            S[begin : begin + i+1] = self.S0 * self.u**np.arange(0, i+1, 1) * self.d**np.arange(i, -1, -1)
            begin += i+1
        return S 
    
    # Calculates stock price tree for EQP and Trigeorgis methods
    def log_stock_tree(self):
        S = np.zeros((self.N+1) * (self.N+2) // 2)
        begin = 0
        # fill out tree
        for i in range(0, self.N+1):
            S[begin : begin + i+1]  = self.S0 * np.exp(i*self.dxd) * np.exp(self.dxu-self.dxd)**np.arange(0, i+1)
            begin += i+1
        return S
    
    # returns option price tree for American and European options
    # S is a stock tree  which can be generated with the above functions
    def option_tree(self, S):
        disc = np.exp(-self.r * self.dt)
        # calculate immediate exercise payoffs
        opt_vals = np.zeros((self.N+1) * (self.N+2) // 2)
        if self.option_type.lower() == 'call':
            opt_vals = np.maximum(opt_vals, S-self.K)
        else: # put
            opt_vals = np.maximum(opt_vals, self.K-S)
        
        prevbegin = len(opt_vals) - self.N - 1
        if self.american:
            EV = np.zeros(self.N + 1)
            for i in range(self.N, 0, -1):
                EV[:i] = (opt_vals[prevbegin+1 : prevbegin + i+1] * self.pu) + (opt_vals[prevbegin : prevbegin + i] * self.pd)
                begin = prevbegin-i # = (i-1) * (i) // 2
                opt_vals[begin : begin+i] =  np.maximum(disc * EV[:i], opt_vals[begin : begin+i])
                prevbegin = begin
        else: # european; does not generate entire tree
            C = opt_vals[prevbegin:]
            for i in np.arange(self.N, 0, -1):
                C = disc * (self.pu * C[1:i+1] + self.pd * C[0:i])
            return C
        return opt_vals
    
    # returns the value of the option based on the stock tree
    def option_value (self, S):        
        return round(self.option_tree(S)[0], 2)
    
    # be sure to change sigma
    def calc_delta(self, method = "TRG"):
        self.__set_vars__(method)
        if(not self.american):
            S = self.default_stock_tree()
            d1 = (np.log(S / self.K) + (self.r + 0.5 * self.sigma**2) * self.T) / (self.sigma * np.sqrt(self.T))
            if self.option_type.lower() == 'call':
                return norm.cdf(d1)
            elif self.option_type.lower() == 'put':
                return norm.cdf(d1) - 1
            raise Exception("option type must be call or put!")
        
        if method == "TRG" or method == "EQP":
            S = self.log_stock_tree()
        else:
            S = self.default_stock_tree()
        opt_vals = self.option_tree(S)
        return (opt_vals[2] - opt_vals[1])/(S[2] - S[1])


class findIV():
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)
    def __init__(self, minimum, maximum, decimals, modelInstance = None):
        self.min, self.max, self.decimals, self.model = minimum, maximum, decimals, modelInstance
    def truncate(self, num):
        return int(num * 10**self.decimals) / 10**self.decimals
        
    def findClosest (self, option_val):
        self.option_val = option_val
        if(self.max == self.min):
            raise Exception("search space is 0")
        if (self.decimals < 0):
            raise Exception ("can't have negative decimal precision")
        self.best, self.bestdif = -1, float('inf')

        origmin = self.min
        origmax = self.max
        try: 
            while(True):
                    self.update()
        except:
            self.min = origmin
            self.max = origmax
        return self.best
    
    def update(self):
        if(self.min >= self.max):
            raise Exception("no search space remaining")
        mid = self.truncate((self.min+self.max)/2)
        self.model.sigma = mid
        currdif = self.model.TRG() - self.option_val
        if(abs(currdif) < self.bestdif):
            self.best = mid
            self.bestdif = abs(currdif)
        if(currdif > 0):
            self.max = round(mid - (10**(-self.decimals)), self.decimals)
        elif(currdif < 0):
            self.min =round(mid + (10**(-self.decimals)), self.decimals)
        else:
            raise Exception("found!")
        
class FromRow():
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)
    def __init__ (self, N, S0, minIV, maxIV, IVPrecision):
        self.N,  self.S0, self.IVInstance = N, S0, findIV(minIV, maxIV, IVPrecision)

    # returns IV and Delta of option described by row
    def find(self, row):
        model = binomial_model.fromSeries(row, self.S0, self.N)
        self.IVInstance.model = model
        IV = self.IVInstance.findClosest(row['mid'])
        model.sigma = IV
        return IV, round(model.calc_delta(), self.IVInstance.decimals)
    
    def process_row(self, row):
        result = self.find(row)
        return pd.Series(result, index=['IV', 'Delta'])

def fillDFIVDelta(options_data, N, S0, minIV, maxIV, IVPrecision):
    a = FromRow(N = N, S0 = S0, minIV = minIV, maxIV = maxIV, IVPrecision = IVPrecision)
    results = Parallel(n_jobs=-1)(delayed(a.process_row)(row) for _, row in options_data.iterrows())
    options_data[['IV', 'Delta']] = pd.DataFrame(results, index=options_data.index)
    return options_data