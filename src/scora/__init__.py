"""SCORA: Standard-aligned Countermeasure Optimization for Risk Assessment."""

from .models import (
    AttackGraph,
    Countermeasure,
    CountermeasureCatalog,
    ModelInput,
    OptimizationConfig,
)
from .solver import (
    compute_log_p_and_log_I,
    solve_min_cost_given_risk_threshold,
    solve_min_risk_given_budget,
    worst_residual_path,
)

__all__ = [
    "AttackGraph",
    "Countermeasure",
    "CountermeasureCatalog",
    "ModelInput",
    "OptimizationConfig",
    "compute_log_p_and_log_I",
    "solve_min_cost_given_risk_threshold",
    "solve_min_risk_given_budget",
    "worst_residual_path",
]

__version__ = "1.0.0"
