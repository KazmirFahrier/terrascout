from __future__ import annotations

import unittest

import numpy as np

from terrascout.safety.collision_guard import SafetySupervisor
from terrascout.sim.geometry import Point2D, Pose2D, distance
from terrascout.sim.world import LidarDetection, MovingAgent, OrchardWorld, ScenarioConfig


class SafetySupervisorTest(unittest.TestCase):
    def test_supervisor_stops_inside_stop_radius(self) -> None:
        supervisor = SafetySupervisor(stop_radius_m=1.0, slow_radius_m=2.0)

        decision = supervisor.supervise(
            Pose2D(0.0, 0.0, 0.0),
            left_mps=1.0,
            right_mps=1.0,
            worker_detections=[LidarDetection(0.5, 0.0, "worker")],
            observation_age_s=0.0,
            predicted_workers=[],
        )

        self.assertEqual(decision.left_mps, 0.0)
        self.assertTrue(decision.intervened)
        self.assertTrue(decision.stopped)

    def test_supervisor_scales_inside_slow_radius(self) -> None:
        supervisor = SafetySupervisor(stop_radius_m=1.0, slow_radius_m=3.0)

        decision = supervisor.supervise(
            Pose2D(0.0, 0.0, 0.0),
            left_mps=1.0,
            right_mps=1.0,
            worker_detections=[],
            observation_age_s=0.0,
            predicted_workers=[(1, 2.0, 0.0)],
        )

        self.assertAlmostEqual(decision.left_mps, 0.5)
        self.assertAlmostEqual(decision.right_mps, 0.5)
        self.assertTrue(decision.intervened)
        self.assertFalse(decision.stopped)

    def test_supervisor_leaves_clear_path_unchanged(self) -> None:
        supervisor = SafetySupervisor(stop_radius_m=1.0, slow_radius_m=2.0)

        decision = supervisor.supervise(
            Pose2D(0.0, 0.0, 0.0),
            left_mps=0.8,
            right_mps=0.7,
            worker_detections=[],
            observation_age_s=0.0,
            predicted_workers=[(1, 5.0, 0.0)],
        )

        self.assertEqual(decision.left_mps, 0.8)
        self.assertEqual(decision.right_mps, 0.7)
        self.assertFalse(decision.intervened)

    def test_retreat_moves_straight_away_from_the_nearest_worker(self) -> None:
        supervisor = SafetySupervisor(retreat_speed_mps=0.6)
        pose = Pose2D(0.0, 0.0, 0.0)

        ahead = supervisor.retreat(pose, [LidarDetection(1.0, 0.1, "worker")], [])
        behind = supervisor.retreat(pose, [LidarDetection(-0.9, 0.7, "worker")], [])
        predicted = supervisor.retreat(pose, [], [(1, 1.1, 0.0)])

        self.assertEqual(ahead, (-0.6, -0.6))
        self.assertEqual(behind, (0.6, 0.6))
        self.assertEqual(predicted, (-0.6, -0.6))

    def test_retreat_stays_put_between_workers_and_without_one_nearby(self) -> None:
        supervisor = SafetySupervisor()
        pose = Pose2D(0.0, 0.0, 0.0)
        front, back = LidarDetection(1.0, 0.0, "worker"), LidarDetection(-1.8, 0.0, "worker")

        self.assertEqual(supervisor.retreat(pose, [front, back], []), (0.0, 0.0))
        self.assertEqual(supervisor.retreat(pose, [LidarDetection(5.0, 0.0, "worker")], []), (0.0, 0.0))
        self.assertEqual(supervisor.retreat(pose, [LidarDetection(0.7, 0.0, "tree")], []), (0.0, 0.0))
        with self.assertRaises(ValueError):
            SafetySupervisor(retreat_speed_mps=-0.1)

    def test_worker_dynamics_respect_rover_safety_bubble(self) -> None:
        world = OrchardWorld(ScenarioConfig(worker_count=0, random_seed=7))
        world.workers = [
            MovingAgent(
                position=Point2D(0.9, 0.0),
                velocity=np.array([-0.2, 0.0]),
            )
        ]

        world.step_workers(dt=0.1, avoid_pose=Pose2D(0.0, 0.0, 0.0), avoid_radius_m=1.25)

        # Projection onto the boundary can round one ULP below the radius.
        self.assertGreaterEqual(
            distance(world.workers[0].position, Point2D(0.0, 0.0)), 1.25 - 1e-12
        )
        self.assertGreater(world.workers[0].velocity[0], 0.0)


if __name__ == "__main__":
    unittest.main()
