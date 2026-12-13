"""CLI entrypoint for eagle-draft-acceptance-simulator."""
import argparse
import json
import sys
from typing import List, Optional

from .core import DraftTreeConfig, SimulatorError, simulate_monte_carlo, sweep_optimal_gamma


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eagle-draft-acceptance-simulator",
        description="Simulate EAGLE draft trees and find optimal speculative decoding depth gamma.",
    )
    parser.add_argument("--max-depth", type=int, default=7, help="Maximum draft depth to sweep")
    parser.add_argument("--branching", type=int, default=2, help="Branching factor per depth")
    parser.add_argument("--alpha", type=float, default=0.72, help="Base single-candidate acceptance")
    parser.add_argument("--decay", type=float, default=0.90, help="Depth acceptance decay factor")
    parser.add_argument("--steps", type=int, default=2000, help="Monte Carlo steps for verification")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed")
    parser.add_argument("--demo", action="store_true", help="Run default EAGLE tree sweep")
    args = parser.parse_args(argv)

    try:
        cfg = DraftTreeConfig(
            max_depth=args.max_depth,
            branching_factor=args.branching,
            base_acceptance=args.alpha,
            depth_decay=args.decay,
        )
        sweep = sweep_optimal_gamma(cfg)
        mc = simulate_monte_carlo(cfg, depth=sweep.optimal_gamma, steps=args.steps, seed=args.seed)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "optimal_gamma": sweep.optimal_gamma,
                    "expected_tokens_per_step": sweep.best_metrics.expected_tokens_per_step,
                    "speedup": sweep.best_metrics.speedup,
                    "total_draft_nodes": sweep.best_metrics.total_draft_nodes,
                    "monte_carlo_tokens_per_step": mc.empirical_tokens_per_step,
                    "abs_error": mc.abs_error,
                },
                indent=2,
            )
        )
        return 0
    except SimulatorError as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
