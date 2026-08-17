import math

import pytest

from examples.cognisafe3d import build_case_study
from scora import (
    AttackGraph,
    Countermeasure,
    CountermeasureCatalog,
    ModelInput,
    OptimizationConfig,
    compute_log_p_and_log_I,
    solve_min_cost_given_risk_threshold,
    solve_min_risk_given_budget,
    worst_residual_path,
)


RISK_CASES = [
    (4.0, 10.0, 3.675, {"M1018_ProjectAdminRole", "M1040_TLS"}),
    (3.5, 12.0, 3.0, {"M1018_ProjectAdminRole", "M1026_AuthACL"}),
    (3.0, 12.0, 3.0, {"M1018_ProjectAdminRole", "M1026_AuthACL"}),
    (2.5, 16.0, 2.25, {"M1018_ProjectAdminRole", "M1032_SSO", "M1030_K8sNetPol"}),
    (
        2.0,
        19.0,
        1.8,
        {
            "M1018_ProjectAdminRole",
            "M1030_TrustedNetworks",
            "M1032_SSO",
            "M1030_K8sNetPol",
        },
    ),
    (
        1.5,
        23.0,
        1.26,
        {
            "M1018_UserAccountManagement",
            "M1018_ProjectAdminRole",
            "M1030_TrustedNetworks",
            "M1032_SSO",
            "M1030_K8sNetPol",
        },
    ),
]

BUDGET_CASES = [
    (5.0, 5.0, 6.0, {"M1030_TrustedNetworks", "M1032_SSO"}),
    (10.0, 10.0, 3.675, {"M1018_ProjectAdminRole", "M1040_TLS"}),
    (15.0, 14.0, 2.625, {"M1018_ProjectAdminRole", "M1032_SSO", "M1026_AuthACL"}),
    (
        20.0,
        20.0,
        1.575,
        {
            "M1018_UserAccountManagement",
            "M1018_ProjectAdminRole",
            "M1032_SSO",
            "M1030_K8sNetPol",
        },
    ),
    (
        25.0,
        23.0,
        1.26,
        {
            "M1018_UserAccountManagement",
            "M1018_ProjectAdminRole",
            "M1030_TrustedNetworks",
            "M1032_SSO",
            "M1030_K8sNetPol",
        },
    ),
    (
        30.0,
        28.0,
        1.134,
        {
            "M1018_UserAccountManagement",
            "M1018_ProjectAdminRole",
            "M1030_TrustedNetworks",
            "M1026_ElevationPolicy",
            "M1032_SSO",
            "M1030_K8sNetPol",
        },
    ),
]


def tiny_graph():
    return AttackGraph(
        nodes={"s", "t"},
        edges={"e": ("s", "t")},
        sources={"s"},
        targets={"t"},
        p_edge={"e": 0.5},
        I_base={"t": 10.0},
    )


def test_rejects_probability_outside_unit_interval():
    with pytest.raises(ValueError):
        AttackGraph(
            nodes={"s", "t"},
            edges={"e": ("s", "t")},
            sources={"s"},
            targets={"t"},
            p_edge={"e": 1.1},
            I_base={"t": 10.0},
        )


def test_rejects_mixed_countermeasure_scope():
    graph = tiny_graph()
    catalog = CountermeasureCatalog(
        [Countermeasure("cm", cost=1.0, scope={"e", "t"}, effectiveness=0.5)]
    )
    with pytest.raises(ValueError, match="only edges OR only targets"):
        ModelInput(graph, catalog, OptimizationConfig(risk_threshold=4.0))


def test_rejects_both_optimization_modes_at_once():
    with pytest.raises(ValueError, match="alternative optimization modes"):
        OptimizationConfig(risk_threshold=4.0, budget=10.0)


def test_implemented_countermeasure_requires_zero_incremental_cost():
    with pytest.raises(ValueError, match="already implemented"):
        Countermeasure(
            "cm", cost=1.0, scope={"e"}, effectiveness=0.5, implemented=True
        )


def test_worst_residual_path_chooses_highest_risk_path():
    graph = AttackGraph(
        nodes={"s", "a", "b", "t"},
        edges={
            "e1": ("s", "a"),
            "e2": ("a", "t"),
            "e3": ("s", "b"),
            "e4": ("b", "t"),
        },
        sources={"s"},
        targets={"t"},
        p_edge={"e1": 0.8, "e2": 0.5, "e3": 0.9, "e4": 0.6},
        I_base={"t": 10.0},
    )
    nodes, edges, log_risk = worst_residual_path(
        graph, graph.log_p_edge_base, graph.log_I_base
    )
    assert nodes == ["s", "b", "t"]
    assert edges == ["e3", "e4"]
    assert math.exp(log_risk) == pytest.approx(5.4)


def test_infeasible_risk_threshold_reports_infeasible():
    graph = AttackGraph(
        nodes={"s", "t"},
        edges={"e": ("s", "t")},
        sources={"s"},
        targets={"t"},
        p_edge={"e": 1.0},
        I_base={"t": 10.0},
    )
    catalog = CountermeasureCatalog(
        [Countermeasure("cm", cost=1.0, scope={"e"}, effectiveness=0.9)]
    )
    result = solve_min_cost_given_risk_threshold(
        ModelInput(graph, catalog, OptimizationConfig(risk_threshold=1.0)),
        iter_max=20,
    )
    assert result["status"] == "Infeasible"


def test_budget_mode_has_no_artificial_risk_floor():
    graph = AttackGraph(
        nodes={"s", "t"},
        edges={"e": ("s", "t")},
        sources={"s"},
        targets={"t"},
        p_edge={"e": 1e-10},
        I_base={"t": 1.0},
    )
    catalog = CountermeasureCatalog(
        [
            Countermeasure("cm1", cost=1.0, scope={"e"}, effectiveness=0.01),
            Countermeasure("cm2", cost=1.0, scope={"e"}, effectiveness=0.01),
        ]
    )
    result = solve_min_risk_given_budget(
        ModelInput(graph, catalog, OptimizationConfig(budget=2.0)),
        iter_max=20,
    )
    assert result["status"] == "Optimal"
    assert result["total_cost"] == pytest.approx(2.0)
    assert result["worst_path_risk"] == pytest.approx(1e-14)
    assert set(result["selected_cms"]) == {"cm1", "cm2"}


def test_baseline_case_study_risk():
    graph, catalog, _, _ = build_case_study()
    x = {cm.id: 0.0 for cm in catalog.items}
    log_p, log_i = compute_log_p_and_log_I(graph, catalog, x)
    _, _, log_risk = worst_residual_path(graph, log_p, log_i)
    assert math.exp(log_risk) == pytest.approx(10.0)


@pytest.mark.parametrize("threshold,cost,risk,portfolio", RISK_CASES)
def test_risk_constrained_reference_points(threshold, cost, risk, portfolio):
    graph, catalog, _, _ = build_case_study()
    result = solve_min_cost_given_risk_threshold(
        ModelInput(graph, catalog, OptimizationConfig(risk_threshold=threshold)),
        iter_max=500,
    )
    assert result["status"] == "Optimal"
    assert result["total_cost"] == pytest.approx(cost)
    assert result["worst_path_risk"] == pytest.approx(risk)
    assert set(result["selected_cms"]) == portfolio


@pytest.mark.parametrize("budget,cost,risk,portfolio", BUDGET_CASES)
def test_budget_constrained_reference_points(budget, cost, risk, portfolio):
    graph, catalog, _, _ = build_case_study()
    result = solve_min_risk_given_budget(
        ModelInput(graph, catalog, OptimizationConfig(budget=budget)),
        iter_max=500,
    )
    assert result["status"] == "Optimal"
    assert result["total_cost"] == pytest.approx(cost)
    assert result["worst_path_risk"] == pytest.approx(risk)
    assert set(result["selected_cms"]) == portfolio
