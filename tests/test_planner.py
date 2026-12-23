from __future__ import annotations

import unittest

import numpy as np

from terrascout.plan.astar import GridAStarPlanner
from terrascout.sim.collision import segment_clearance
from terrascout.sim.geometry import Point2D, Pose2D, distance
from terrascout.sim.world import OrchardWorld, ScenarioConfig


class PlannerTest(unittest.TestCase):
    def test_planner_returns_waypoints_for_orchard_lane(self) -> None:
        world = OrchardWorld(ScenarioConfig(rows=5, trees_per_row=8, worker_count=0, random_seed=2))
        planner = GridAStarPlanner(world)
        path = planner.plan(Pose2D(1.0, 0.8, 1.2), world.row_goals[0])

        self.assertGreater(len(path), 1)
        self.assertLess(distance(path[-1], world.row_goals[0]), 1.0)

    def test_segment_check_agrees_with_the_distance_to_every_tree(self) -> None:
        world = OrchardWorld(ScenarioConfig(worker_count=0, random_seed=4))
        planner = GridAStarPlanner(world)
        rng = np.random.default_rng(6)
        answers = []
        for margin_m in (0.0, 0.15):
            for _ in range(300):
                start = Point2D(float(rng.uniform(1, 24)), float(rng.uniform(1, 34)))
                end = Point2D(
                    min(24.0, max(1.0, start.x + float(rng.uniform(-3, 3)))),
                    min(34.0, max(1.0, start.y + float(rng.uniform(-3, 3)))),
                )
                nearest_m = min(segment_clearance(start, end, tree) for tree in world.trees)
                expected = nearest_m > planner.config.tree_radius_m + margin_m
                answers.append(expected)
                self.assertEqual(
                    planner.segment_is_safe(start, end, clearance_margin_m=margin_m), expected
                )
        self.assertGreater(sum(answers), 50)
        self.assertGreater(answers.count(False), 50)


if __name__ == "__main__":
    unittest.main()

