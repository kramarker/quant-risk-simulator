import numpy as np
import pandas as pd
import pytest

from src import config
from src.metrics import (
    build_path_statistics,
    compute_annualized_return,
    compute_max_drawdown,
    compute_sharpe_ratio,
    compute_var_cvar,
    summarize_simulations,
)
from src.simulator import compute_terminal_returns, simulate_equity_curves


def test_equity_curves_start_at_initial_capital_and_compound():
    # TODO: verify edge cases
    returns = np.array([[0.10, -0.50], [0.0, 0.0]])
    curves = simulate_equity_curves(1_000.0, returns)
    assert curves.shape == (2, 3)
    np.testing.assert_allclose(curves[0], [1_000.0, 1_100.0, 550.0])
    np.testing.assert_allclose(curves[1], [1_000.0, 1_000.0, 1_000.0])
    np.testing.assert_allclose(compute_terminal_returns(curves, 1_000.0), [-0.45, 0.0])


def test_max_drawdown_on_known_curve():
    assert compute_max_drawdown(np.array([100.0, 120.0, 90.0, 130.0])) == pytest.approx(-0.25)


def test_var_and_cvar_on_known_distribution():
