import numpy as np
from calculations import portfolio_performance


def run_monte_carlo(mean_returns, cov_matrix, risk_free_rate, num_portfolios=10000):

    num_assets = len(mean_returns)

    results = np.zeros((3, num_portfolios))

    for i in range(num_portfolios):

        weights = np.random.random(num_assets)
        weights /= np.sum(weights)

        portfolio_return, portfolio_std = portfolio_performance(
            weights,
            mean_returns,
            cov_matrix
        )

        results[0, i] = portfolio_return
        results[1, i] = portfolio_std
        results[2, i] = (portfolio_return - risk_free_rate) / portfolio_std

    return results


