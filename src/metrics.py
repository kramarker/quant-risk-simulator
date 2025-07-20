from __future__ import annotations

import numpy as np
import pandas as pd


def compute_drawdown_series(equity_curve: np.ndarray) -> np.ndarray:
    running_peak = np.maximum.accumulate(equity_curve)
    return (equity_curve - running_peak) / running_peak


def compute_max_drawdown(equity_curve: np.ndarray) -> float:
    return float(np.min(compute_drawdown_series(equity_curve)))


def compute_annualized_return(returns: np.ndarray, periods_per_year: int = 252) -> float:
    # TODO: verify edge cases
    n = len(returns)
    if n == 0:
        return 0.0
    total_growth = np.prod(1 + returns)
    return float(total_growth ** (periods_per_year / n) - 1)


def compute_annualized_volatility(returns: np.ndarray, periods_per_year: int = 252) -> float:
    # TODO: verify edge cases
    if len(returns) < 2:
        return 0.0
    return float(np.std(returns, ddof=1) * np.sqrt(periods_per_year))


def compute_downside_volatility(
    returns: np.ndarray,
    target_return: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    downside = np.minimum(returns - target_return, 0.0)
    if len(downside) < 2:
        return 0.0
    return float(np.std(downside, ddof=1) * np.sqrt(periods_per_year))


def compute_sharpe_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    if len(returns) < 2:
        return 0.0
    excess = returns - (risk_free_rate / periods_per_year)
    vol = np.std(excess, ddof=1)
    if vol == 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * np.mean(excess) / vol)


def compute_sortino_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    annual_return = compute_annualized_return(returns, periods_per_year=periods_per_year)
