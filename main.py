from __future__ import annotations

from pathlib import Path
import json
import pandas as pd

from src.config import (
    INITIAL_CAPITAL,
    N_SIMULATIONS,
    N_DAYS,
    RISK_FREE_RATE,
    PERIODS_PER_YEAR,
    RUIN_THRESHOLD,
    PLOT_PATHS,
    RANDOM_STATE,
    SHOW_PLOTS,
    SAVE_PLOTS,
    HISTORICAL_RETURNS_PATH,
    SCENARIOS,
)
from src.returns import (
    generate_normal_returns,
    generate_student_t_returns,
    load_historical_returns,
    bootstrap_block_returns,
    bootstrap_iid_returns,
)
from src.simulator import simulate_equity_curves
from src.metrics import build_path_statistics, summarize_simulations
from src.plots import (
    plot_equity_curves,
    plot_percentile_cone,
    plot_final_value_histogram,
    plot_drawdown_histogram,
    plot_scenario_final_value_boxplot,
    plot_scenario_drawdown_boxplot,
)


def get_returns_for_scenario(
    scenario: dict,
    scenario_seed: int | None,
) -> tuple[pd.DataFrame | None, object]:
    model = scenario["model"]

    if model == "normal":
        returns = generate_normal_returns(
            n_simulations=N_SIMULATIONS,
            n_days=N_DAYS,
            mean=scenario["mean"],
            std=scenario["std"],
            random_state=scenario_seed,
        )
        return None, returns

    if model == "student_t":
        returns = generate_student_t_returns(
            n_simulations=N_SIMULATIONS,
            n_days=N_DAYS,
            mean=scenario["mean"],
            std=scenario["std"],
            df=scenario["df"],
            random_state=scenario_seed,
        )
        return None, returns

    if model in {"iid_bootstrap", "block_bootstrap"}:
        historical = load_historical_returns(HISTORICAL_RETURNS_PATH)
        if model == "iid_bootstrap":
            returns = bootstrap_iid_returns(
                historical_returns=historical,
                n_simulations=N_SIMULATIONS,
                n_days=N_DAYS,
                random_state=scenario_seed,
            )
        else:
