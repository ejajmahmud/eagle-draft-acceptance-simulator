"""Core EAGLE-style draft tree acceptance model, cost analysis, and Monte Carlo verifier."""
import random
from dataclasses import dataclass
from typing import Optional, Tuple


class SimulatorError(ValueError):
    """Raised when speculative decoding tree parameters are invalid."""


@dataclass(frozen=True)
class DraftTreeConfig:
    """Configuration for EAGLE speculative draft tree and target verification cost."""

    max_depth: int = 8
    branching_factor: int = 2
    branching_schedule: Optional[Tuple[int, ...]] = None
    base_acceptance: float = 0.70
    depth_decay: float = 0.90
    draft_step_cost: float = 0.06
    verify_base_cost: float = 1.0
    verify_cost_per_node: float = 0.004
    max_tree_nodes: Optional[int] = None


@dataclass(frozen=True)
class TreeStepMetrics:
    """Analytical metrics for a given draft depth gamma."""

    gamma: int
    total_draft_nodes: int
    depth_acceptance_probs: Tuple[float, ...]
    expected_accepted_draft_tokens: float
    expected_tokens_per_step: float
    draft_cost: float
    verify_cost: float
    total_step_cost: float
    speedup: float


@dataclass(frozen=True)
class GammaSweepResult:
    """Result of sweeping draft depths 1..max_depth to maximize speedup."""

    optimal_gamma: int
    best_metrics: TreeStepMetrics
    all_depths: Tuple[TreeStepMetrics, ...]


@dataclass(frozen=True)
class MonteCarloResult:
    """Empirical validation via discrete speculative step trials."""

    gamma: int
    steps: int
    empirical_accepted_draft: float
    empirical_tokens_per_step: float
    empirical_speedup: float
    analytical_tokens_per_step: float
    abs_error: float


def _validate_config(cfg: DraftTreeConfig) -> None:
    if cfg.max_depth < 1:
        raise SimulatorError("max_depth must be >= 1.")
    if cfg.branching_factor < 1:
        raise SimulatorError("branching_factor must be >= 1.")
    if not (0.0 < cfg.base_acceptance <= 1.0):
        raise SimulatorError("base_acceptance must be in (0.0, 1.0].")
    if not (0.0 < cfg.depth_decay <= 1.0):
        raise SimulatorError("depth_decay must be in (0.0, 1.0].")
    if cfg.draft_step_cost < 0 or cfg.verify_base_cost <= 0 or cfg.verify_cost_per_node < 0:
        raise SimulatorError("Cost parameters must be non-negative (verify_base_cost > 0).")
    if cfg.branching_schedule is not None:
        if len(cfg.branching_schedule) < cfg.max_depth:
            raise SimulatorError("branching_schedule length must be >= max_depth.")
        if any(b < 1 for b in cfg.branching_schedule):
            raise SimulatorError("All branching_schedule entries must be >= 1.")
    if cfg.max_tree_nodes is not None and cfg.max_tree_nodes < 1:
        raise SimulatorError("max_tree_nodes must be >= 1.")


def _branch_width_at_depth(cfg: DraftTreeConfig, depth: int) -> int:
    if cfg.branching_schedule is not None:
        return cfg.branching_schedule[depth - 1]
    return cfg.branching_factor


def _depth_hit_probability(cfg: DraftTreeConfig, depth: int, width: int) -> float:
    """Probability that at least one of `width` sibling candidates at `depth` matches target."""
    single_alpha = min(0.9999, cfg.base_acceptance * (cfg.depth_decay ** (depth - 1)))
    return min(0.9999, 1.0 - (1.0 - single_alpha) ** width)


def _compute_tree_node_counts(cfg: DraftTreeConfig, gamma: int) -> int:
    """Count total draft nodes across depths 1..gamma under branching & optional budget cap."""
    total_nodes = 0
    frontier = 1
    for d in range(1, gamma + 1):
        width = _branch_width_at_depth(cfg, d)
        layer_nodes = frontier * width
        if cfg.max_tree_nodes is not None and total_nodes + layer_nodes > cfg.max_tree_nodes:
            remaining = max(0, cfg.max_tree_nodes - total_nodes)
            total_nodes += remaining
            break
        total_nodes += layer_nodes
        frontier = layer_nodes
    return total_nodes


def evaluate_draft_depth(cfg: DraftTreeConfig, gamma: int) -> TreeStepMetrics:
    """Analytically compute expected accepted tokens, step cost, and speedup at depth gamma."""
    _validate_config(cfg)
    if gamma < 1 or gamma > cfg.max_depth:
        raise SimulatorError(f"gamma must be in [1, {cfg.max_depth}].")

    depth_probs = []
    survival = 1.0
    expected_draft_accepted = 0.0
    for d in range(1, gamma + 1):
        width = _branch_width_at_depth(cfg, d)
        tau_d = _depth_hit_probability(cfg, d, width)
        depth_probs.append(round(tau_d, 6))
        survival *= tau_d
        expected_draft_accepted += survival

    expected_tokens = 1.0 + expected_draft_accepted
    total_nodes = _compute_tree_node_counts(cfg, gamma)
    draft_cost = gamma * cfg.draft_step_cost
    verify_cost = cfg.verify_base_cost + total_nodes * cfg.verify_cost_per_node
    total_cost = draft_cost + verify_cost
    speedup = (expected_tokens * cfg.verify_base_cost) / total_cost

    return TreeStepMetrics(
        gamma=gamma,
        total_draft_nodes=total_nodes,
        depth_acceptance_probs=tuple(depth_probs),
        expected_accepted_draft_tokens=round(expected_draft_accepted, 6),
        expected_tokens_per_step=round(expected_tokens, 6),
        draft_cost=round(draft_cost, 6),
        verify_cost=round(verify_cost, 6),
        total_step_cost=round(total_cost, 6),
        speedup=round(speedup, 6),
    )


def sweep_optimal_gamma(cfg: DraftTreeConfig) -> GammaSweepResult:
    """Evaluate all depths 1..max_depth and return the speedup-maximizing gamma."""
    _validate_config(cfg)
    results = tuple(evaluate_draft_depth(cfg, g) for g in range(1, cfg.max_depth + 1))
    best = max(results, key=lambda m: (m.speedup, -m.gamma))
    return GammaSweepResult(optimal_gamma=best.gamma, best_metrics=best, all_depths=results)


def simulate_monte_carlo(
    cfg: DraftTreeConfig,
    depth: int,
    steps: int = 2000,
    seed: int = 0,
) -> MonteCarloResult:
    """Run Monte Carlo verification steps to cross-check analytical expectations."""
    if steps < 1:
        raise SimulatorError("steps must be >= 1.")
    analytical = evaluate_draft_depth(cfg, depth)
    rng = random.Random(seed)

    total_draft_accepted = 0
    for _ in range(steps):
        accepted_this_step = 0
        for tau_d in analytical.depth_acceptance_probs:
            if rng.random() < tau_d:
                accepted_this_step += 1
            else:
                break
        total_draft_accepted += accepted_this_step

    emp_draft = total_draft_accepted / steps
    emp_tokens = 1.0 + emp_draft
    emp_speedup = (emp_tokens * cfg.verify_base_cost) / analytical.total_step_cost
    err = abs(emp_tokens - analytical.expected_tokens_per_step)

    return MonteCarloResult(
        gamma=depth,
        steps=steps,
        empirical_accepted_draft=round(emp_draft, 6),
        empirical_tokens_per_step=round(emp_tokens, 6),
        empirical_speedup=round(emp_speedup, 6),
        analytical_tokens_per_step=analytical.expected_tokens_per_step,
        abs_error=round(err, 6),
    )
