"""EAGLE Draft Acceptance Simulator: analytical + Monte Carlo tree speculative decoding."""
from .core import (
    DraftTreeConfig,
    GammaSweepResult,
    MonteCarloResult,
    SimulatorError,
    TreeStepMetrics,
    evaluate_draft_depth,
    simulate_monte_carlo,
    sweep_optimal_gamma,
)

__version__ = "0.1.0"
__all__ = [
    "DraftTreeConfig",
    "GammaSweepResult",
    "MonteCarloResult",
    "SimulatorError",
    "TreeStepMetrics",
    "evaluate_draft_depth",
    "simulate_monte_carlo",
    "sweep_optimal_gamma",
]
