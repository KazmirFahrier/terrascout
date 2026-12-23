"""Compare grid A* and Hybrid A* on deterministic orchard plans."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from terrascout.eval.benchmarks import PlannerBenchmarkRow, run_planner_benchmark


def run(output: Path = Path("artifacts/planner_benchmark.csv")) -> list[PlannerBenchmarkRow]:
    return run_planner_benchmark(output)


def main() -> None:
    rows = run()
    grid = {(row.seed, row.case): row for row in rows if row.planner == "grid_astar"}
    hybrid = {(row.seed, row.case): row for row in rows if row.planner == "hybrid_astar"}
    own = [key for key, row in hybrid.items() if row.outcome in {"connector", "search"}]
    grid_effort = sum(grid[key].steering_effort_rad for key in own)
    hybrid_effort = sum(hybrid[key].steering_effort_rad for key in own)
    reduction = (grid_effort - hybrid_effort) / grid_effort if grid_effort else 0.0
    print(
        f"cases={len(hybrid)} hybrid_own_routes={len(own)} "
        f"grid_mean_ms={sum(row.wall_time_ms for row in grid.values()) / len(grid):.2f} "
        f"hybrid_mean_ms={sum(row.wall_time_ms for row in hybrid.values()) / len(hybrid):.2f} "
        f"steering_reduction={reduction:.3f}"
    )


if __name__ == "__main__":
    main()
