"""
convergence.py — Stopping criteria for the LLM down-selection pipeline.

Stop when:
  - Speed ceiling improves < 1 mph for 3 consecutive iterations
  - Max iterations reached (default 10)
  - Pass rate plateaus (delta < 0.02) for 3 consecutive iterations
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class IterationResult:
    """Summary metrics from one pipeline iteration."""
    iteration: int
    speed_ceiling_mph: float
    mean_boundary_speed_mph: float
    pass_rate: float
    n_boundary_points: int
    model_path: str
    n_candidates_screened: Optional[int] = None
    winning_strategy: Optional[str] = None


@dataclass
class ConvergenceConfig:
    """Convergence detection parameters."""
    max_iterations: int = 10
    speed_plateau_threshold_mph: float = 1.0
    speed_plateau_window: int = 3
    pass_rate_plateau_threshold: float = 0.02
    pass_rate_plateau_window: int = 3


def check_convergence(
    history: List[IterationResult],
    config: ConvergenceConfig = ConvergenceConfig(),
) -> tuple[bool, str]:
    """
    Check if the pipeline should stop.

    Returns
    -------
    (converged, reason) : tuple[bool, str]
        converged is True if a stopping criterion is met.
        reason describes which criterion triggered.
    """
    if len(history) >= config.max_iterations:
        return True, f"Max iterations reached ({config.max_iterations})"

    # Speed ceiling plateau
    if len(history) >= config.speed_plateau_window + 1:
        recent = history[-config.speed_plateau_window:]
        baseline = history[-(config.speed_plateau_window + 1)].speed_ceiling_mph
        deltas = [r.speed_ceiling_mph - baseline for r in recent]
        max_improvement = max(deltas)
        if max_improvement < config.speed_plateau_threshold_mph:
            return True, (
                f"Speed ceiling plateau: max improvement "
                f"{max_improvement:.2f} mph < {config.speed_plateau_threshold_mph} mph "
                f"over last {config.speed_plateau_window} iterations"
            )

    # Pass rate plateau
    if len(history) >= config.pass_rate_plateau_window + 1:
        recent = history[-config.pass_rate_plateau_window:]
        baseline = history[-(config.pass_rate_plateau_window + 1)].pass_rate
        deltas = [abs(r.pass_rate - baseline) for r in recent]
        max_delta = max(deltas)
        if max_delta < config.pass_rate_plateau_threshold:
            return True, (
                f"Pass rate plateau: max delta "
                f"{max_delta:.4f} < {config.pass_rate_plateau_threshold} "
                f"over last {config.pass_rate_plateau_window} iterations"
            )

    return False, ""


def best_model(history: List[IterationResult]) -> IterationResult:
    """Return the iteration with the highest speed ceiling."""
    return max(history, key=lambda r: r.speed_ceiling_mph)
