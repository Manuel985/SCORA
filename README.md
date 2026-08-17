# SCORA

SCORA (**Standard-aligned Countermeasure Optimization for Risk Assessment**) is a Python framework for selecting cybersecurity countermeasures over probabilistic attack graphs.

It supports two optimization modes:

- **Risk-constrained:** minimize countermeasure cost while keeping the worst residual attack-path risk below a prescribed threshold.
- **Budget-constrained:** minimize the worst residual attack-path risk under a fixed mitigation budget.

SCORA uses a MILP-based constraint-generation procedure with exact worst-residual-path separation and a lexicographic refinement of the primary optimum.

## Requirements

- Python >= 3.10
- PuLP >= 3.0 (CBC is used as the MILP solver through PuLP)

## Installation

From the repository root:

```bash
python -m pip install -e .
```

## Reproduce the CRITIS 2026 case study

```bash
python examples/cognisafe3d.py
```

The example reproduces the CogniSafe3D-inspired case study used in the associated CRITIS 2026 paper, including the six risk-threshold and six budget-constrained optimization points.

## Basic API

The main public objects are:

- `AttackGraph`
- `Countermeasure`
- `CountermeasureCatalog`
- `OptimizationConfig`
- `ModelInput`
- `solve_min_cost_given_risk_threshold(...)`
- `solve_min_risk_given_budget(...)`
- `worst_residual_path(...)`

The complete construction of an attack graph, countermeasure catalogue, and both optimization modes is shown in `examples/cognisafe3d.py`.

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The regression tests include the reference results reported for the CRITIS 2026 case study and checks for the main model and solver invariants.

## Associated publication

M. Drago, P. Lollini, and A. Bondavalli, **"Optimizing Countermeasure Selection in Standard-Compliant Cybersecurity Risk Assessment"**, accepted at CRITIS 2026. DOI to be added when available.

## License

SCORA is released under the MIT License. See `LICENSE`.
