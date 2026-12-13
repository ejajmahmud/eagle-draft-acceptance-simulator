"""Unit tests for eagle_draft_acceptance_simulator."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from eagle_draft_acceptance_simulator import (
    DraftTreeConfig,
    SimulatorError,
    evaluate_draft_depth,
    simulate_monte_carlo,
    sweep_optimal_gamma,
)
from eagle_draft_acceptance_simulator.cli import main


class TestEagleDraftAcceptanceSimulator(unittest.TestCase):
    def test_analytical_matches_monte_carlo(self) -> None:
        cfg = DraftTreeConfig(max_depth=5, branching_factor=2, base_acceptance=0.7, depth_decay=0.9)
        mc = simulate_monte_carlo(cfg, depth=4, steps=10000, seed=123)
        self.assertLess(mc.abs_error, 0.08)
        self.assertGreater(mc.empirical_speedup, 1.5)

    def test_wider_branching_increases_acceptance_at_higher_verify_cost(self) -> None:
        narrow = evaluate_draft_depth(DraftTreeConfig(max_depth=4, branching_factor=1), gamma=4)
        wide = evaluate_draft_depth(DraftTreeConfig(max_depth=4, branching_factor=3), gamma=4)
        self.assertGreater(wide.expected_tokens_per_step, narrow.expected_tokens_per_step)
        self.assertGreater(wide.verify_cost, narrow.verify_cost)

    def test_sweep_finds_interior_optimum_when_draft_cost_is_significant(self) -> None:
        cfg = DraftTreeConfig(
            max_depth=10,
            branching_factor=2,
            base_acceptance=0.65,
            depth_decay=0.80,
            draft_step_cost=0.18,
            verify_cost_per_node=0.01,
        )
        sweep = sweep_optimal_gamma(cfg)
        self.assertGreaterEqual(sweep.optimal_gamma, 1)
        self.assertLess(sweep.optimal_gamma, 10)
        self.assertEqual(len(sweep.all_depths), 10)

    def test_invalid_configurations_raise(self) -> None:
        with self.assertRaises(SimulatorError):
            evaluate_draft_depth(DraftTreeConfig(base_acceptance=0.0), gamma=1)
        with self.assertRaises(SimulatorError):
            evaluate_draft_depth(DraftTreeConfig(max_depth=3), gamma=4)
        with self.assertRaises(SimulatorError):
            simulate_monte_carlo(DraftTreeConfig(), depth=2, steps=0)

    def test_cli_demo_and_error(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            rc = main(["--demo", "--steps", "1000"])
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["status"], "ok")
        self.assertGreater(data["speedup"], 1.0)

        err = io.StringIO()
        with redirect_stderr(err):
            rc_err = main(["--alpha", "1.5"])
        self.assertEqual(rc_err, 1)
