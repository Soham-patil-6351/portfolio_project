import numpy as np
from data_loader import load_prices
from calculations import (
    calculate_returns,
    calculate_mean_returns,
    calculate_covariance_matrix
)
from simulation import run_monte_carlo


def main():

    # Load price data
    prices = load_prices()

    # Calculate returns
    returns = calculate_returns(prices)

    # Calculate statistics
    mean_returns = calculate_mean_returns(returns)
    cov_matrix = calculate_covariance_matrix(returns)

    # Daily risk free rate
    risk_free_rate = 0.02 / 252

    # Run simulation
    results = run_monte_carlo(
        mean_returns,
        cov_matrix,
        risk_free_rate
    )

    # Find best Sharpe ratio
    max_sharpe_index = np.argmax(results[2])

    print("Optimal Portfolio:")
    print("Expected Return:", results[0, max_sharpe_index])
    print("Risk (Std Dev):", results[1, max_sharpe_index])
    print("Sharpe Ratio:", results[2, max_sharpe_index])


if __name__ == "__main__":
    main()
