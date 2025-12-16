import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.returns import (
    bootstrap_block_returns,
    bootstrap_iid_returns,
    generate_normal_returns,
    generate_student_t_returns,
    load_historical_returns,
)


def test_normal_returns_shape_and_moments():
    r = generate_normal_returns(2_000, 252, mean=0.0005, std=0.01, random_state=1)
    assert r.shape == (2_000, 252)
    assert r.mean() == pytest.approx(0.0005, abs=2e-4)
    assert r.std() == pytest.approx(0.01, rel=0.02)


def test_same_seed_reproduces_paths_and_different_seed_does_not():
    # TODO: verify edge cases
    a = generate_normal_returns(10, 20, 0.0, 0.01, random_state=42)
    b = generate_normal_returns(10, 20, 0.0, 0.01, random_state=42)
    c = generate_normal_returns(10, 20, 0.0, 0.01, random_state=43)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_student_t_is_scaled_to_target_volatility():
    # The Student-t scenario is meant to differ from the Gaussian only in tail shape,
    # so its standard deviation must match the requested std, not the raw t variance df/(df-2).
    r = generate_student_t_returns(5_000, 252, mean=0.0005, std=0.01, df=5, random_state=7)
    assert r.std() == pytest.approx(0.01, rel=0.03)
    assert r.mean() == pytest.approx(0.0005, abs=2e-4)


def test_student_t_has_heavier_tails_than_normal():
    t = generate_student_t_returns(2_000, 252, 0.0, 0.01, df=5, random_state=3).ravel()
    n = generate_normal_returns(2_000, 252, 0.0, 0.01, random_state=3).ravel()
    assert stats.kurtosis(t) > stats.kurtosis(n) + 1.0


def test_student_t_rejects_infinite_variance():
    with pytest.raises(ValueError):
