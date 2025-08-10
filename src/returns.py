from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_normal_returns(
    n_simulations: int,
    n_days: int,
    mean: float,
    std: float,
    random_state: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    return rng.normal(loc=mean, scale=std, size=(n_simulations, n_days))


def generate_student_t_returns(
    n_simulations: int,
    n_days: int,
    mean: float,
    std: float,
    df: int,
    random_state: int | None = None,
) -> np.ndarray:
    if df <= 2:
        raise ValueError("df must be > 2 for finite variance.")

    rng = np.random.default_rng(random_state)
    raw = rng.standard_t(df=df, size=(n_simulations, n_days))

    # Standardize Student-t to unit variance, then scale to desired std
    standardized = raw / np.sqrt(df / (df - 2))
    return mean + std * standardized


def load_historical_returns(csv_path: str) -> np.ndarray:
    # TODO: verify edge cases
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Historical returns file not found: {csv_path}")

    df = pd.read_csv(path)

    possible_return_cols = ["return", "returns", "daily_return", "pct_return"]
    for col in possible_return_cols:
        if col in df.columns:
            returns = df[col].dropna().to_numpy(dtype=float)
            if len(returns) == 0:
                raise ValueError("Historical return column exists but is empty.")
            return returns

    possible_price_cols = [
        "Adj Close",
        "adj_close",
        "adjusted_close",
