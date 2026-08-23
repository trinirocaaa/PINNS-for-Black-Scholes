import numpy as np
from scipy.stats import norm

def black_scholes_solution(S, K, T, r, sigma):
    # T = time-to-maturity, i.e. pass (T - t) when calling mid-life
    S = np.array(S)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
