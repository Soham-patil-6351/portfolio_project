import numpy as np


def calculate_returns(prices):
    """
    Calculate daily percentage returns using NumPy
    Formula:
    (P_t - P_t-1) / P_t-1
    """

    returns = (prices[1:] - prices[:-1]) / prices[:-1]
    return returns


def calculate_mean_returns(returns):
    """
    Calculate average return of each stock
    """

    return np.mean(returns, axis=0)


def calculate_covariance_matrix(returns):
    """
    Calculate covariance matrix
    """

    return np.cov(returns.T)


def portfolio_performance(weights, mean_returns, cov_matrix):
    """
    Calculate portfolio return and risk
    """

    portfolio_return = np.dot(weights, mean_returns)

    portfolio_std = np.sqrt(
        np.dot(weights.T, np.dot(cov_matrix, weights))
    )

    return portfolio_return, portfolio_std