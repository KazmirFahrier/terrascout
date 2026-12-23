from __future__ import annotations

import unittest
from math import atan2, hypot

from terrascout.eval.benchmarks import run_planner_benchmark
from terrascout.plan.hybrid_astar import HybridAStarPlanner, HybridPlannerConfig
from terrascout.sim.geometry import Point2D, Pose2D, distance, wrap_angle
from terrascout.sim.world import OrchardWorld, ScenarioConfig


class HybridAStarPlannerTest(unittest.TestCase):
    def test_analytic_connector_solves_clear_path_before_lattice_search(self) -> None:
        world = OrchardWorld(ScenarioConfig(rows=4, trees_per_row=4, worker_count=0, random_seed=1))
        planner = HybridAStarPlanner(
            world,
            HybridPlannerConfig(max_expansions=0, goal_tolerance_m=0.2),
        )
        start = Pose2D(0.8, 0.8, 0.0)
        goal = Pose2D(7.0, 0.8, 0.0)

        path = planner.plan(start, goal)

        self.assertEqual(path[0], start)
        self.assertEqual(path[-1], goal)
        self.assertLessEqual(len(path), 3)

    def test_hybrid_planner_returns_heading_aware_path(self) -> None:
        world = OrchardWorld(ScenarioConfig(rows=5, trees_per_row=8, worker_count=0, random_seed=2))
        planner = HybridAStarPlanner(
            world,
            HybridPlannerConfig(max_expansions=12_000, goal_tolerance_m=0.9),
        )
        goal = Pose2D(world.row_goals[0].x, world.row_goals[0].y, 1.57)

        path = planner.plan(Pose2D(1.0, 0.8, 1.2), goal)

        self.assertGreater(len(path), 2)
        self.assertLess(distance(path[-1], goal), 0.01)
        self.assertTrue(any(abs(wrap_angle(pose.theta - 1.2)) > 0.2 for pose in path[1:]))

    def test_hybrid_path_has_consistent_segment_headings(self) -> None:
        world = OrchardWorld(ScenarioConfig(rows=5, trees_per_row=8, worker_count=0, random_seed=5))
        planner = HybridAStarPlanner(world)
        goal = Pose2D(world.row_goals[-1].x, world.row_goals[-1].y, 0.0)

        path = planner.plan(Pose2D(1.0, 0.8, 0.2), goal)

        for current, nxt in zip(path, path[1:]):
            segment = atan2(nxt.y - current.y, nxt.x - current.x)
            if hypot(nxt.x - current.x, nxt.y - current.y) > 0.2:
                self.assertLess(abs(wrap_angle(segment - current.theta)), 1.8)

    def test_planner_benchmark_reports_both_measured_paths(self) -> None:
        rows = run_planner_benchmark(seeds=[7, 11], cases=6)
        grid = [row for row in rows if row.planner == "grid_astar"]
        hybrid = [row for row in rows if row.planner == "hybrid_astar"]

        self.assertEqual([row.case for row in grid], [row.case for row in hybrid])
        self.assertTrue(all(row.waypoint_count > 1 and row.path_length_m > 0 for row in rows))
        # The earlier benchmark compared grid A* with its own fallback route in every case.
        self.assertIn("search", {row.outcome for row in hybrid})
        for grid_row, hybrid_row in zip(grid, hybrid):
            if hybrid_row.outcome in {"connector", "search"}:
                self.assertNotAlmostEqual(
                    grid_row.steering_effort_rad, hybrid_row.steering_effort_rad
                )

    def test_planner_names_the_method_that_found_the_route(self) -> None:
        world = OrchardWorld(ScenarioConfig(rows=4, trees_per_row=4, worker_count=0, random_seed=1))
        start, behind_trees = Pose2D(0.8, 0.8, 0.0), Pose2D(9.0, 9.0, 0.0)
        outcomes = []
        for config, goal in (
            (HybridPlannerConfig(max_expansions=0, goal_tolerance_m=0.2), Pose2D(7.0, 0.8, 0.0)),
            (HybridPlannerConfig(max_expansions=0), behind_trees),
        ):
            planner = HybridAStarPlanner(world, config)
            self.assertTrue(planner.plan(start, goal))
            outcomes.append(planner.last_outcome)
        world.trees = [Point2D(4.0, float(y) / 4) for y in range(48)]
        planner = HybridAStarPlanner(world, HybridPlannerConfig(max_expansions=10))
        self.assertEqual(planner.plan(Pose2D(2.0, 3.0, 0.0), Pose2D(7.0, 3.0, 0.0)), [])

        self.assertEqual([*outcomes, planner.last_outcome], ["connector", "grid_fallback", "blocked"])


if __name__ == "__main__":
    unittest.main()
