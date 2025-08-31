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
    # TODO: verify edge cases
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
            returns = bootstrap_block_returns(
                historical_returns=historical,
                n_simulations=N_SIMULATIONS,
                n_days=N_DAYS,
                block_size=scenario.get("block_size", 5),
                random_state=scenario_seed,
            )
        return pd.DataFrame({"historical_return": historical}), returns

    raise ValueError(f"Unsupported model: {model}")


def save_summary_json(summary: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)


def print_summary(name: str, summary: dict) -> None:
    print(f"\nScenario: {name}")
    print("-" * 60)
    for key, value in summary.items():
        if isinstance(value, (int, float)):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")


def main() -> None:
    # TODO: verify edge cases
    results_root = Path("results")
    results_root.mkdir(exist_ok=True)

    summary_rows: list[dict] = []
    comparison_frames: list[pd.DataFrame] = []

    for i, scenario in enumerate(SCENARIOS):
        scenario_name = scenario["name"]
        scenario_seed = None if RANDOM_STATE is None else RANDOM_STATE + i
        scenario_dir = results_root / scenario_name
        scenario_dir.mkdir(parents=True, exist_ok=True)

        try:
            _, simulated_returns = get_returns_for_scenario(scenario, scenario_seed)
        except FileNotFoundError:
            print(
                f"\nSkipping scenario '{scenario_name}' because "
                f"{HISTORICAL_RETURNS_PATH} was not found."
            )
            continue

        equity_curves = simulate_equity_curves(
            initial_capital=INITIAL_CAPITAL,
            returns=simulated_returns,
        )

        path_stats = build_path_statistics(
            equity_curves=equity_curves,
            returns=simulated_returns,
            initial_capital=INITIAL_CAPITAL,
            risk_free_rate=RISK_FREE_RATE,
            periods_per_year=PERIODS_PER_YEAR,
        )

        summary = summarize_simulations(
            path_stats=path_stats,
            initial_capital=INITIAL_CAPITAL,
            ruin_threshold=RUIN_THRESHOLD,
        )
        summary["scenario"] = scenario_name

        print_summary(scenario_name, summary)

        path_stats.to_csv(scenario_dir / "path_statistics.csv", index=False)
        save_summary_json(summary, scenario_dir / "summary.json")

        final_values = path_stats["final_value"].to_numpy()
