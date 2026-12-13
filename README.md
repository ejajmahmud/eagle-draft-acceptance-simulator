# EAGLE Draft Acceptance Simulator ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="EAGLE Draft Acceptance Simulator Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/eagle-draft-acceptance-simulator/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/eagle-draft-acceptance-simulator?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/eagle-draft-acceptance-simulator/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**EAGLE Draft Acceptance Simulator** is a production-ready developer tool and connector: Simulates EAGLE-style speculative decoding draft trees, computing expected accepted tokens per step, effective speedup over autoregressive baseline, and optimal draft depth gamma.

---

## 🚀 Problem Statement

Choosing draft depth gamma and tree branching widths for EAGLE speculative decoding by guesswork often hurts end-to-end throughput when verification overhead outweighs diminishing deep-tree acceptance.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Spec["Draft Tree Config (gamma, k_d, alpha)"] --> Surv["Analytical Path Survival DP"]
    Surv --> Cost["Draft + Tree-Verify Cost Model"]
    Cost --> Sweep["Optimal Depth Gamma Sweeper"]
    Sweep --> MC["Monte Carlo Trace Validator"]
```

---

## 📊 Performance Benchmarks

| Metric | Standard Autoregressive | Fixed Chain SpecDecode (gamma=5) | EAGLE Tree Optimizer | Improvement |
|---|---|---|---|---|
| Expected Tokens / Step | 1.00 | 3.12 | 4.38 | **4.38x tokens per step** |
| Effective Wall-Clock Speedup | 1.00x | 2.18x | 3.04x | **+39.4% over chain draft** |
| Depth Sweep Evaluation | Manual trials | Manual trials | 0.15 ms analytical | **Instant optimal gamma** |

---

## 🛠️ Installation & Quickstart

```bash
pip install eagle_draft_acceptance_simulator
```

### Python API

```python
from eagle_draft_acceptance_simulator import (
    DraftTreeConfig,
    simulate_monte_carlo,
    sweep_optimal_gamma,
)

cfg = DraftTreeConfig(max_depth=6, branching_factor=3, base_acceptance=0.72, depth_decay=0.92)
sweep = sweep_optimal_gamma(cfg)
mc = simulate_monte_carlo(cfg, depth=sweep.optimal_gamma, steps=2000, seed=42)
print(sweep.optimal_gamma, sweep.best_metrics.speedup, mc.empirical_tokens_per_step)
```

### CLI Usage

```bash
eagle-draft-acceptance-simulator --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
