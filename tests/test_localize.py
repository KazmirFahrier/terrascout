from __future__ import annotations

import unittest

from terrascout.eval.benchmarks import (
    RELOCALIZATION_SUCCESS_M,
    percentile,
    run_localization_benchmark,
)
from terrascout.localize.particle import ParticleLocalizer
from terrascout.sim.geometry import Pose2D, distance
from terrascout.sim.world import OrchardWorld, ScenarioConfig


class ParticleLocalizerTest(unittest.TestCase):
    def test_particle_filter_refines_coarse_pose_prior(self) -> None:
        world = OrchardWorld(ScenarioConfig(rows=4, trees_per_row=6, worker_count=0, random_seed=4))
        truth = Pose2D(5.0, 6.0, 0.7)
        localizer = ParticleLocalizer.gaussian(
            1500,
            mean=Pose2D(5.5, 5.7, 0.55),
            std=(0.8, 0.8, 0.35),
            seed=9,
        )

        for _ in range(3):
            localizer.update(world.local_lidar_detections(truth, include_workers=False), world.trees)

        self.assertLess(distance(localizer.estimate(), truth), 0.25)
        self.assertLessEqual(len(localizer.particles), 1500)
        self.assertGreaterEqual(len(localizer.particles), localizer.min_particles)

    def test_scan_match_reset_recovers_from_wide_pose_prior(self) -> None:
        world = OrchardWorld(ScenarioConfig(rows=4, trees_per_row=6, worker_count=0, random_seed=7))
        truth = Pose2D(6.13, 9.28, 0.55)
        localizer = ParticleLocalizer.gaussian(
            3000,
            mean=Pose2D(9.45, 7.35, 0.94),
            std=(2.2, 2.2, 0.63),
            seed=107,
        )

        localizer.scan_match_reset(world.local_lidar_detections(truth, include_workers=False), world.trees)

        self.assertLess(distance(localizer.estimate(), truth), 0.20)

    def test_kld_resampling_adapts_particle_count(self) -> None:
        localizer = ParticleLocalizer.gaussian(
            900,
            mean=Pose2D(1.0, 2.0, 0.2),
            std=(0.1, 0.1, 0.04),
            seed=12,
        )
        localizer.weights[:] = 1e-6
        localizer.weights[:5] = 1.0
        localizer.weights /= localizer.weights.sum()

        localizer.resample()

        self.assertLess(len(localizer.particles), 900)
        self.assertGreaterEqual(len(localizer.particles), localizer.min_particles)
        self.assertAlmostEqual(float(localizer.weights.sum()), 1.0)

    def test_gaussian_constructor_accepts_mission_particle_floor(self) -> None:
        localizer = ParticleLocalizer.gaussian(
            500,
            mean=Pose2D(1.0, 2.0, 0.2),
            std=(0.2, 0.2, 0.1),
            seed=14,
            min_particles=450,
        )

        self.assertEqual(localizer.min_particles, 450)
        self.assertEqual(localizer.max_particles, 500)

    def test_localization_benchmark_meets_l2_acceptance_metric(self) -> None:
        rows = run_localization_benchmark(large_seeds=[])
        errors = [row.final_pose_error_m for row in rows]

        self.assertGreater(min(row.prior_position_error_m for row in rows), 3.0)
        self.assertLessEqual(max(row.prior_heading_error_deg for row in rows), 30.0)
        self.assertLess(percentile(errors, 95), 0.15)
        self.assertLessEqual(max(row.particle_count for row in rows), 500)

    def test_localization_benchmark_keeps_failures_in_the_large_orchard(self) -> None:
        rows = run_localization_benchmark(seeds=[], large_seeds=range(12))
        recovered = sum(row.final_pose_error_m <= RELOCALIZATION_SUCCESS_M for row in rows)

        self.assertEqual({row.layout for row in rows}, {"large"})
        # Rows of trees repeat, so a match shifted by one row can win. Both outcomes must show.
        self.assertGreaterEqual(recovered, 8)
        self.assertLess(recovered, len(rows))


if __name__ == "__main__":
    unittest.main()
