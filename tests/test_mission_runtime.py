"""Measure runtime without coverage instrumentation: pytest -m performance --no-cov."""

import pytest

from terrascout.runner.mission import run_mission

RUNTIME_BUDGET_S = 15.0


@pytest.mark.performance
@pytest.mark.parametrize("planner_kind", ["grid", "hybrid"])
def test_mission_completes_within_runtime_budget(planner_kind: str) -> None:
    # Other load on a shared machine only adds time, so the fastest of three runs counts.
    fastest_s = float("inf")
    for _ in range(3):
        metrics = run_mission(seed=7, planner_kind=planner_kind)
        assert metrics.inspected_rows == metrics.total_rows
        assert metrics.collisions == 0
        fastest_s = min(fastest_s, metrics.wall_time_s)
        if fastest_s < RUNTIME_BUDGET_S:
            break
    assert fastest_s < RUNTIME_BUDGET_S
