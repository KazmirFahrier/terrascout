"""Reusable benchmark suites for TerraScout."""

from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import permutations
from math import atan2, cos, hypot, pi, sin
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Sequence, TypeVar

import numpy as np
from numpy.typing import NDArray

from terrascout.control.pid import DriveController
from terrascout.localize.particle import ParticleLocalizer
from terrascout.mapping.ekf_slam import EkfSlam, EkfSlamConfig
from terrascout.plan.astar import GridAStarPlanner
from terrascout.plan.hybrid_astar import HybridAStarPlanner
from terrascout.runner.mission import (
    LOCALIZER_MAX_DETECTIONS,
    LOCALIZER_SIGMA_M,
    MissionMetrics,
    run_mission,
    write_metrics_csv,
)
from terrascout.scheduler.value_iteration import InspectionScheduler, SchedulerConfig
from terrascout.sim.geometry import Point2D, Pose2D, distance, wrap_angle
from terrascout.sim.rover import DifferentialDriveRover
from terrascout.sim.world import LidarDetection, OrchardWorld, ScenarioConfig
from terrascout.tracking.kalman import MultiObjectTracker

Item = TypeVar("Item")
Result = TypeVar("Result")


@dataclass(frozen=True)
class PlannerBenchmarkRow:
    seed: int
    planner: str
    waypoint_count: int
    path_length_m: float
    steering_effort_rad: float
    wall_time_ms: float
    case: int = 0
    # Hybrid A* reports "connector", "search", "grid_fallback" or "blocked".
    outcome: str = "search"


@dataclass(frozen=True)
class ControlBenchmarkRow:
    seed: int
    slip_fraction: float
    max_cross_track_error_m: float
    heading_settle_time_s: float
    heading_overshoot_fraction: float
    wall_time_ms: float


@dataclass(frozen=True)
class SlamBenchmarkRow:
    seed: int
    landmark_count: int
    mean_observations: float
    final_pose_error_m: float
    mean_landmark_error_m: float
    p95_landmark_error_m: float
    covariance_trace: float
    wall_time_ms: float
    mean_pose_error_m: float = 0.0
    max_pose_error_m: float = 0.0
    dead_reckoning_error_m: float = 0.0
    mean_nees: float = 0.0
    duration_s: float = 0.0
    route_completed: bool = False
    tree_contacts: int = 0


@dataclass(frozen=True)
class TrackingBenchmarkRow:
    seed: int
    worker_count: int
    track_count: int
    mean_prediction_error_m: float
    association_accuracy: float
    wall_time_ms: float
    detection_recall: float = 0.0
    prediction_samples: int = 0


@dataclass(frozen=True)
class LocalizationBenchmarkRow:
    seed: int
    prior_position_error_m: float
    prior_heading_error_deg: float
    final_pose_error_m: float
    particle_count: int
    wall_time_ms: float
    layout: str = "small"


@dataclass(frozen=True)
class SchedulerBenchmarkRow:
    seed: int
    goal_count: int
    scheduler_value: float
    oracle_value: float
    optimality_gap_percent: float
    iterations: int
    wall_time_ms: float


@dataclass(frozen=True)
class ResourceSchedulerBenchmarkRow:
    seed: int
    goal_count: int
    inspected_goals: int
    scheduler_value: float
    oracle_value: float
    optimality_gap_percent: float
    battery_budget_m: float
    daylight_budget_s: float
    iterations: int
    wall_time_ms: float


@dataclass(frozen=True)
class EndToEndBenchmarkRow:
    seed: int
    rows: int
    trees_per_row: int
    worker_count: int
    priority_goals: int
    inspected_goals: int
    success_rate: float
    collisions: int
    mission_time_s: float
    wall_time_s: float
    mean_localization_error_m: float
    scheduler_dropped_goals: int
    replans: int
    pose_source: str = "particle"
    status: str = "not_started"
    scheduled_goals: int = 0


@dataclass(frozen=True)
class StressScenario:
    name: str
    planner: str
    pose_source: str
    workers: int = 1


@dataclass(frozen=True)
class StressSummaryRow:
    scenario: str
    planner: str
    pose_source: str
    runs: int
    mean_success_rate: float
    total_collisions: int
    mean_localization_error_m: float
    mean_wall_time_s: float
    max_scheduler_drops: int


DEFAULT_MISSION_SEEDS = list(range(100))
DEFAULT_BENCHMARK_SEEDS = [2, 3, 5, 7, 11]
PLANNER_CASES_PER_SEED = 40
TRACKING_ACCEPTANCE_SEEDS = list(range(100))
LOCALIZATION_ACCEPTANCE_SEEDS = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
LARGE_LOCALIZATION_SEEDS = list(range(60))
RELOCALIZATION_SUCCESS_M = 0.25
SLAM_ACCEPTANCE_SEEDS = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
DEFAULT_STRESS_SEEDS = [2, 7, 11]
DEFAULT_ACCEPTANCE_SEEDS = [
    2,
    3,
    5,
    7,
    11,
    13,
    17,
    19,
    23,
    29,
    31,
    37,
    41,
    43,
    47,
    53,
    59,
    61,
    67,
    71,
]
DEFAULT_STRESS_SCENARIOS = [
    StressScenario("grid_truth", "grid", "truth"),
    StressScenario("grid_particle", "grid", "particle"),
    StressScenario("grid_slam_clear", "grid", "slam", workers=0),
    StressScenario("hybrid_slam_clear", "hybrid", "slam", workers=0),
]


def run_mission_benchmark(
    output: Path = Path("artifacts/benchmark.csv"),
    seeds: Sequence[int] | None = None,
    jobs: int | None = None,
) -> list[MissionMetrics]:
    """Run the default mission on one hundred orchards."""

    metrics = _map_parallel(run_mission, list(seeds or DEFAULT_MISSION_SEEDS), jobs)
    write_metrics_csv(metrics, output)
    return metrics


def _map_parallel(
    function: Callable[[Item], Result], items: Sequence[Item], jobs: int | None = None
) -> list[Result]:
    """Run independent seeded experiments on several processor cores, in input order."""

    workers = min(len(items), jobs or os.cpu_count() or 1)
    if workers <= 1:
        return [function(item) for item in items]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, items))


def run_control_benchmark(
    output: Path = Path("artifacts/control_benchmark.csv"),
    seeds: Sequence[int] | None = None,
) -> list[ControlBenchmarkRow]:
    """Evaluate L0 straight-line tracking and 90-degree heading-step response."""

    rows: list[ControlBenchmarkRow] = []
    for seed in list(seeds or range(10)):
        started = perf_counter()
        rng = np.random.default_rng(seed)
        slip_fraction = float(rng.uniform(0.0, 0.08))
        max_cross_track = _straight_line_cross_track_error(slip_fraction)
        settle_time, overshoot_fraction = _heading_step_response(slip_fraction)
        rows.append(
            ControlBenchmarkRow(
                seed=seed,
                slip_fraction=slip_fraction,
                max_cross_track_error_m=max_cross_track,
                heading_settle_time_s=settle_time,
                heading_overshoot_fraction=overshoot_fraction,
                wall_time_ms=(perf_counter() - started) * 1000.0,
            )
        )

    _write_csv(rows, output)
    return rows


def run_planner_benchmark(
    output: Path = Path("artifacts/planner_benchmark.csv"),
    seeds: Sequence[int] | None = None,
    cases: int = PLANNER_CASES_PER_SEED,
    jobs: int | None = None,
) -> list[PlannerBenchmarkRow]:
    """Compare grid A* and Hybrid A* from random reachable poses to random row goals."""

    rows = [
        row
        for seed_rows in _map_parallel(
            partial(_planner_rows, cases=cases), list(seeds or DEFAULT_BENCHMARK_SEEDS), jobs
        )
        for row in seed_rows
    ]
    _write_csv(rows, output)
    return rows


def _planner_rows(seed: int, cases: int) -> list[PlannerBenchmarkRow]:
    world = OrchardWorld(ScenarioConfig(rows=8, trees_per_row=14, worker_count=0, random_seed=seed))
    rng = np.random.default_rng(seed + 9_000)
    grid = GridAStarPlanner(world)
    hybrid = HybridAStarPlanner(world)
    rows: list[PlannerBenchmarkRow] = []
    for case in range(cases):
        start = _random_free_pose(world, grid, rng)
        goal = world.row_goals[int(rng.integers(len(world.row_goals)))]

        started = perf_counter()
        grid_path = grid.plan(start, goal)
        grid_ms = (perf_counter() - started) * 1000.0
        started = perf_counter()
        hybrid_path = hybrid.plan(start, Pose2D(goal.x, goal.y, 0.0))
        hybrid_ms = (perf_counter() - started) * 1000.0

        for planner, path, wall_time_ms, outcome in (
            ("grid_astar", grid_path, grid_ms, "search" if grid_path else "blocked"),
            (
                "hybrid_astar",
                [Point2D(pose.x, pose.y) for pose in hybrid_path],
                hybrid_ms,
                hybrid.last_outcome,
            ),
        ):
            rows.append(
                PlannerBenchmarkRow(
                    seed=seed,
                    planner=planner,
                    waypoint_count=len(path),
                    path_length_m=_point_length(path),
                    steering_effort_rad=_point_steering_effort(path, start.theta),
                    wall_time_ms=wall_time_ms,
                    case=case,
                    outcome=outcome,
                )
            )
    return rows


def _random_free_pose(
    world: OrchardWorld, planner: GridAStarPlanner, rng: np.random.Generator
) -> Pose2D:
    while True:
        pose = Pose2D(
            float(rng.uniform(0.0, world.width_m)),
            float(rng.uniform(0.0, world.height_m)),
            float(rng.uniform(-pi, pi)),
        )
        if planner.segment_is_safe(pose, pose, clearance_margin_m=0.1):
            return pose


def run_slam_benchmark(
    output: Path = Path("artifacts/slam_benchmark.csv"),
    seeds: Sequence[int] | None = None,
    jobs: int | None = None,
) -> list[SlamBenchmarkRow]:
    """Drive a serpentine through 12x30 orchards with slip, encoder, and gyro errors."""

    rows = _map_parallel(_slam_row, list(seeds or SLAM_ACCEPTANCE_SEEDS), jobs)
    _write_csv(rows, output)
    return rows


def _slam_row(seed: int, dt: float = 0.05, time_limit_s: float = 600.0) -> SlamBenchmarkRow:
    world = OrchardWorld(ScenarioConfig(rows=12, trees_per_row=30, worker_count=0, random_seed=seed))
    start_pose = Pose2D(
        world.config.width_margin_m + 0.5 * world.config.row_spacing_m, 1.0, pi / 2.0
    )
    rover = DifferentialDriveRover(pose=start_pose, slip_fraction=0.04)
    # The landmark limit protects mission run time. Here it would only hide part of the map.
    slam = EkfSlam(start_pose, replace(EkfSlamConfig(), max_landmarks=len(world.trees)))
    dead_reckoning = DifferentialDriveRover(pose=start_pose)
    controller = DriveController.default()
    waypoints = _slam_acceptance_waypoints(world)
    waypoint_index = tick = 0
    speed_mps = 0.0
    route_completed = False
    pose_errors: list[float] = []
    nees: list[float] = []
    contacts: set[str] = set()
    started = perf_counter()
    while tick * dt < time_limit_s:
        # The controller follows the true pose, so this measures mapping and not driving.
        if distance(rover.pose, waypoints[waypoint_index]) < 0.3:
            if waypoint_index == len(waypoints) - 1:
                route_completed = True
                break
            waypoint_index += 1
        left, right = controller.wheel_commands(
            rover.pose, waypoints[waypoint_index], dt, speed_mps
        )
        before = rover.pose
        rover.command(left, right)
        rover.step(dt)
        contacts |= world.swept_contacts(before, rover.pose, [])
        encoders = world.encoder_sample(rover, dt)
        yaw_rate_rps = world.imu_sample(rover).yaw_rate_rps
        speed_mps = (encoders.left_delta_m + encoders.right_delta_m) / (2.0 * dt)
        slam.predict(speed_mps, yaw_rate_rps, dt)
        half_turn = 0.5 * yaw_rate_rps * dead_reckoning.wheel_base_m
        dead_reckoning.command(speed_mps - half_turn, speed_mps + half_turn)
        dead_reckoning.step(dt)
        if tick % 15 == 0:
            slam.update(world.local_lidar_detections(rover.pose, include_workers=False))
        pose_errors.append(distance(slam.pose, rover.pose))
        nees.append(_pose_nees(slam, rover.pose))
        tick += 1
    landmark_errors = _landmark_errors(slam.landmarks(), world.trees)
    return SlamBenchmarkRow(
        seed=seed,
        landmark_count=slam.landmark_count,
        mean_observations=_mean(slam.landmark_observations),
        final_pose_error_m=pose_errors[-1],
        mean_landmark_error_m=_mean(landmark_errors),
        p95_landmark_error_m=percentile(landmark_errors, 95),
        covariance_trace=float(slam.covariance.trace()),
        wall_time_ms=(perf_counter() - started) * 1000.0,
        mean_pose_error_m=_mean(pose_errors),
        max_pose_error_m=max(pose_errors),
        dead_reckoning_error_m=distance(dead_reckoning.pose, rover.pose),
        mean_nees=_mean(nees),
        duration_s=tick * dt,
        route_completed=route_completed,
        tree_contacts=len(contacts),
    )


def _pose_nees(slam: EkfSlam, truth: Pose2D) -> float:
    """Squared pose error in units of the claimed covariance. A consistent filter averages 3."""

    error = np.array(
        [
            slam.mean[0] - truth.x,
            slam.mean[1] - truth.y,
            wrap_angle(float(slam.mean[2]) - truth.theta),
        ]
    )
    return float(error @ np.linalg.solve(slam.covariance[:3, :3], error))


def _slam_acceptance_waypoints(world: OrchardWorld) -> list[Point2D]:
    """Drive four aisles end to end and change aisles in the headland, clear of every tree."""

    bottom, top = 1.0, world.height_y - 1.0
    waypoints: list[Point2D] = []
    for lane in range(4):
        x = world.config.width_margin_m + (lane + 0.5) * world.config.row_spacing_m
        first, last = (bottom, top) if lane % 2 == 0 else (top, bottom)
        if lane:
            waypoints.append(Point2D(x, first))
        waypoints.append(Point2D(x, last))
    return waypoints


def run_tracking_benchmark(
    output: Path = Path("artifacts/tracking_benchmark.csv"),
    seeds: Sequence[int] | None = None,
    worker_count: int = 10,
    steps: int = 80,
    dt: float = 0.1,
) -> list[TrackingBenchmarkRow]:
    """Evaluate 1-second worker prediction and ID continuity across 100 scenes."""

    rows: list[TrackingBenchmarkRow] = []
    for seed in list(seeds or TRACKING_ACCEPTANCE_SEEDS):
        started = perf_counter()
        rng = np.random.default_rng(seed)
        positions = _initial_worker_positions(rng, worker_count)
        velocities = np.column_stack(
            [
                rng.uniform(-0.25, 0.25, worker_count),
                rng.uniform(-0.20, 0.20, worker_count),
            ]
        )
        tracker = MultiObjectTracker(gate_m=1.0, max_missed=5)
        truth_to_track: dict[int, int] = {}
        correct_associations = 0
        total_associations = 0
        matched_observations = expected_observations = 0
        prediction_errors: list[float] = []

        for step in range(steps):
            detections = _worker_detections(rng, positions)
            tracker.update(detections, dt)
            assignments = _assign_tracks_to_truths(tracker, positions, max_distance_m=0.75)
            if step >= 10:
                expected_observations += worker_count
                total_associations += len(truth_to_track)
                matched_observations += len(assignments)
                future_positions = positions + velocities * 1.0
                predictions = {track_id: np.array([x, y]) for track_id, x, y in tracker.predicted_positions(1.0)}
                for truth_id, track_id in assignments.items():
                    if truth_id in truth_to_track:
                        correct_associations += int(truth_to_track[truth_id] == track_id)
                    else:
                        truth_to_track[truth_id] = track_id
                    if track_id in predictions:
                        prediction_errors.append(
                            float(np.linalg.norm(predictions[track_id] - future_positions[truth_id]))
                        )
            else:
                truth_to_track.update(assignments)
            positions = _advance_workers(positions, velocities, dt)

        rows.append(
            TrackingBenchmarkRow(
                seed=seed,
                worker_count=worker_count,
                track_count=len(tracker.tracks),
                mean_prediction_error_m=_mean(prediction_errors),
                association_accuracy=(
                    correct_associations / total_associations if total_associations else 0.0
                ),
                detection_recall=matched_observations / expected_observations if expected_observations else 0.0,
                prediction_samples=len(prediction_errors),
                wall_time_ms=(perf_counter() - started) * 1000.0,
            )
        )

    _write_csv(rows, output)
    return rows


def run_localization_benchmark(
    output: Path = Path("artifacts/localization_benchmark.csv"),
    seeds: Sequence[int] | None = None,
    large_seeds: Sequence[int] | None = None,
    jobs: int | None = None,
) -> list[LocalizationBenchmarkRow]:
    """Relocalize from a +/-5 m, +/-30 degree prior with the mission's filter settings.

    The small orchard always has its edge in view. The large one is tested in the middle, where
    a shift by one tree or one row looks almost the same.
    """

    rows = _map_parallel(
        partial(_localization_row, layout="small"),
        list(LOCALIZATION_ACCEPTANCE_SEEDS if seeds is None else seeds),
        jobs,
    )
    rows += _map_parallel(
        partial(_localization_row, layout="large"),
        list(LARGE_LOCALIZATION_SEEDS if large_seeds is None else large_seeds),
        jobs,
    )
    _write_csv(rows, output)
    return rows


def _localization_row(seed: int, layout: str) -> LocalizationBenchmarkRow:
    started = perf_counter()
    rng = np.random.default_rng(seed)
    orchard_rows, trees_per_row = (4, 6) if layout == "small" else (30, 14)
    world = OrchardWorld(
        ScenarioConfig(
            rows=orchard_rows, trees_per_row=trees_per_row, worker_count=0, random_seed=seed
        )
    )
    if layout == "small":
        x_range, y_range = (3.0, 8.0), (3.0, 10.0)
    else:
        x_range = (0.5 * world.width_m - 3.0, 0.5 * world.width_m + 3.0)
        y_range = (0.5 * world.height_m - 3.5, 0.5 * world.height_m + 3.5)
    truth = Pose2D(
        x=float(rng.uniform(*x_range)),
        y=float(rng.uniform(*y_range)),
        theta=float(rng.uniform(-1.0, 1.0)),
    )
    prior_radius = float(rng.uniform(3.5, 5.0))
    prior_angle = float(rng.uniform(-pi, pi))
    prior = Pose2D(
        truth.x + prior_radius * cos(prior_angle),
        truth.y + prior_radius * sin(prior_angle),
        wrap_angle(truth.theta + float(rng.uniform(-pi / 6.0, pi / 6.0))),
    )
    localizer = ParticleLocalizer.gaussian(
        3000, mean=prior, std=(2.2, 2.2, pi / 5.0), seed=seed + 100
    )
    localizer.scan_match_reset(
        world.local_lidar_detections(truth, include_workers=False), world.trees
    )
    for _ in range(5):
        localizer.update(
            world.local_lidar_detections(truth, include_workers=False),
            world.trees,
            max_detections=LOCALIZER_MAX_DETECTIONS,
            sigma_m=LOCALIZER_SIGMA_M,
        )
    return LocalizationBenchmarkRow(
        seed=seed,
        prior_position_error_m=distance(prior, truth),
        prior_heading_error_deg=abs(wrap_angle(prior.theta - truth.theta)) * 180.0 / pi,
        final_pose_error_m=distance(localizer.estimate(), truth),
        particle_count=len(localizer.particles),
        wall_time_ms=(perf_counter() - started) * 1000.0,
        layout=layout,
    )


def run_scheduler_benchmark(
    output: Path = Path("artifacts/scheduler_benchmark.csv"),
    seeds: Sequence[int] | None = None,
    goal_count: int = 7,
) -> list[SchedulerBenchmarkRow]:
    """Compare the MDP scheduler policy with a brute-force permutation oracle."""

    rows: list[SchedulerBenchmarkRow] = []
    start = Pose2D(0.0, 0.0, 0.0)
    for seed in list(seeds or DEFAULT_BENCHMARK_SEEDS):
        rng = np.random.default_rng(seed)
        goals = _random_scheduler_goals(rng, goal_count)
        priorities = [float(rng.uniform(0.7, 1.8)) for _ in goals]
        scheduler = InspectionScheduler()
        started = perf_counter()
        order = scheduler.plan_order(start, goals, priorities)
        scheduler_value = _schedule_order_value(start, goals, priorities, order)
        oracle_value = _scheduler_oracle_value(start, goals, priorities)
        wall_time_ms = (perf_counter() - started) * 1000.0
        gap = max(0.0, oracle_value - scheduler_value) / max(1.0, abs(oracle_value)) * 100.0
        rows.append(
            SchedulerBenchmarkRow(
                seed=seed,
                goal_count=goal_count,
                scheduler_value=scheduler_value,
                oracle_value=oracle_value,
                optimality_gap_percent=gap,
                iterations=scheduler.iterations,
                wall_time_ms=wall_time_ms,
            )
        )

    _write_csv(rows, output)
    return rows


def run_resource_scheduler_benchmark(
    output: Path = Path("artifacts/resource_scheduler_benchmark.csv"),
    seeds: Sequence[int] | None = None,
    goal_count: int = 8,
) -> list[ResourceSchedulerBenchmarkRow]:
    """Compare resource-aware scheduling against an exact constrained oracle."""

    rows: list[ResourceSchedulerBenchmarkRow] = []
    start = Pose2D(0.0, 0.0, 0.0)
    benchmark_seeds = list(seeds or range(50))
    for seed in benchmark_seeds:
        rng = np.random.default_rng(seed)
        goals = _random_scheduler_goals(rng, goal_count, max_x=25.0, max_y=25.0)
        priorities = [float(rng.uniform(0.7, 1.8)) for _ in goals]
        battery_budget_m = float(rng.uniform(35.0, 65.0))
        daylight_budget_s = float(rng.uniform(45.0, 85.0))
        scheduler = InspectionScheduler()
        started = perf_counter()
        plan = scheduler.plan_with_resources(
            start,
            goals,
            priorities,
            battery_budget_m=battery_budget_m,
            daylight_budget_s=daylight_budget_s,
        )
        wall_time_ms = (perf_counter() - started) * 1000.0
        oracle_value = _resource_scheduler_oracle_value(
            start,
            goals,
            priorities,
            battery_budget_m,
            daylight_budget_s,
            scheduler.config,
        )
        gap = max(0.0, oracle_value - plan.expected_value) / max(1.0, abs(oracle_value)) * 100.0
        rows.append(
            ResourceSchedulerBenchmarkRow(
                seed=seed,
                goal_count=goal_count,
                inspected_goals=len(plan.order),
                scheduler_value=plan.expected_value,
                oracle_value=oracle_value,
                optimality_gap_percent=gap,
                battery_budget_m=battery_budget_m,
                daylight_budget_s=daylight_budget_s,
                iterations=scheduler.iterations,
                wall_time_ms=wall_time_ms,
            )
        )

    _write_csv(rows, output)
    return rows


def run_stress_benchmark(
    seeds: Sequence[int] | None = None,
    scenarios: Sequence[StressScenario] | None = None,
    detail_output: Path = Path("artifacts/stress_benchmark_detail.csv"),
    summary_output: Path = Path("artifacts/stress_benchmark_summary.csv"),
    jobs: int | None = None,
) -> list[StressSummaryRow]:
    """Run deterministic stress scenarios and write detail/summary CSVs."""

    benchmark_seeds = list(seeds or DEFAULT_STRESS_SEEDS)
    benchmark_scenarios = list(scenarios or DEFAULT_STRESS_SCENARIOS)
    detail_rows: list[dict[str, object]] = []
    summary_rows: list[StressSummaryRow] = []

    for scenario in benchmark_scenarios:
        run = partial(
            _seeded_mission,
            worker_count=scenario.workers,
            planner_kind=scenario.planner,
            pose_source=scenario.pose_source,
        )
        metrics = _map_parallel(run, benchmark_seeds, jobs)
        for result in metrics:
            detail = asdict(result)
            detail["scenario"] = scenario.name
            detail_rows.append(detail)

        summary_rows.append(
            StressSummaryRow(
                scenario=scenario.name,
                planner=scenario.planner,
                pose_source=scenario.pose_source,
                runs=len(metrics),
                mean_success_rate=sum(item.success_rate for item in metrics) / len(metrics),
                total_collisions=sum(item.collisions for item in metrics),
                mean_localization_error_m=sum(item.mean_localization_error_m for item in metrics)
                / len(metrics),
                mean_wall_time_s=sum(item.wall_time_s for item in metrics) / len(metrics),
                max_scheduler_drops=max(item.scheduler_dropped_goals for item in metrics),
            )
        )

    detail_output.parent.mkdir(parents=True, exist_ok=True)
    if detail_rows:
        with detail_output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(detail_rows[0].keys()))
            writer.writeheader()
            writer.writerows(detail_rows)

    _write_csv(summary_rows, summary_output)
    return summary_rows


def run_end_to_end_benchmark(
    output: Path = Path("artifacts/end_to_end_benchmark.csv"),
    seeds: Sequence[int] | None = None,
    rows: int = 30,
    trees_per_row: int = 14,
    worker_count: int = 1,
    priority_goals: int = 10,
    jobs: int | None = None,
) -> list[EndToEndBenchmarkRow]:
    """Run a 30-row priority-pass acceptance benchmark."""

    run = partial(
        _seeded_mission,
        rows=rows,
        trees_per_row=trees_per_row,
        worker_count=worker_count,
        battery_budget_m=700.0,
        daylight_budget_s=900.0,
        max_goals=priority_goals,
    )
    benchmark_seeds = list(seeds or DEFAULT_ACCEPTANCE_SEEDS)
    benchmark_rows: list[EndToEndBenchmarkRow] = []
    for seed, metrics in zip(benchmark_seeds, _map_parallel(run, benchmark_seeds, jobs)):
        benchmark_rows.append(
            EndToEndBenchmarkRow(
                seed=seed,
                rows=rows,
                trees_per_row=trees_per_row,
                worker_count=worker_count,
                priority_goals=priority_goals,
                inspected_goals=metrics.inspected_rows,
                success_rate=metrics.success_rate,
                collisions=metrics.collisions,
                mission_time_s=metrics.mission_time_s,
                wall_time_s=metrics.wall_time_s,
                mean_localization_error_m=metrics.mean_localization_error_m,
                scheduler_dropped_goals=metrics.scheduler_dropped_goals,
                replans=metrics.replans,
                pose_source=metrics.pose_source,
                status=metrics.status,
                scheduled_goals=metrics.scheduled_goals,
            )
        )

    _write_csv(benchmark_rows, output)
    return benchmark_rows


def _seeded_mission(seed: int, **settings: Any) -> MissionMetrics:
    return run_mission(seed=seed, **settings)


def _point_length(points: Sequence[Point2D | Pose2D]) -> float:
    return sum(hypot(b.x - a.x, b.y - a.y) for a, b in zip(points, points[1:]))


def _point_steering_effort(points: Sequence[Point2D], start_theta: float) -> float:
    effort = 0.0
    previous_heading = start_theta
    previous = points[0] if points else Point2D(0.0, 0.0)
    for point in points:
        dx = point.x - previous.x
        dy = point.y - previous.y
        if dx * dx + dy * dy > 1e-9:
            heading = atan2(dy, dx)
            effort += abs(wrap_angle(heading - previous_heading))
            previous_heading = heading
        previous = point
    return effort


def _landmark_errors(estimated: Sequence[Point2D], truth: Sequence[Point2D]) -> list[float]:
    return [
        min(hypot(landmark.x - tree.x, landmark.y - tree.y) for tree in truth)
        for landmark in estimated
    ]


def _straight_line_cross_track_error(slip_fraction: float) -> float:
    controller = DriveController.default()
    rover = DifferentialDriveRover(
        pose=Pose2D(0.0, 0.02, 0.02),
        slip_fraction=slip_fraction,
    )
    goal = Point2D(8.0, 0.0)
    dt = 0.05
    speed_mps = 0.0
    max_cross_track = abs(rover.pose.y)
    for _ in range(180):
        left, right = controller.wheel_commands(rover.pose, goal, dt, speed_mps)
        rover.command(left, right)
        rover.step(dt)
        speed_mps = 0.5 * (rover.left_velocity_mps + rover.right_velocity_mps)
        max_cross_track = max(max_cross_track, abs(rover.pose.y))
    return max_cross_track


def _heading_step_response(slip_fraction: float) -> tuple[float, float]:
    """Turn towards a goal at 90 degrees. Return the settling time and the relative overshoot.

    The rover starts to drive before the turn is finished, so the direction to the goal moves.
    Both values compare the heading with the current direction, not with the initial 90 degrees.
    """

    controller = DriveController.default()
    rover = DifferentialDriveRover(
        pose=Pose2D(0.0, 0.0, 0.0),
        slip_fraction=slip_fraction,
    )
    goal = Point2D(0.0, 5.0)
    dt = 0.05
    speed_mps = overshoot = settle_time = 0.0
    for step in range(60):
        left, right = controller.wheel_commands(rover.pose, goal, dt, speed_mps)
        rover.command(left, right)
        rover.step(dt)
        speed_mps = 0.5 * (rover.left_velocity_mps + rover.right_velocity_mps)
        direction = atan2(goal.y - rover.pose.y, goal.x - rover.pose.x)
        heading_error = wrap_angle(direction - rover.pose.theta)
        overshoot = max(overshoot, -heading_error)
        if abs(heading_error) >= 0.035:
            settle_time = (step + 1) * dt
    return settle_time, overshoot / (0.5 * pi)


def _initial_worker_positions(rng: np.random.Generator, worker_count: int) -> NDArray[np.float64]:
    x_positions = np.linspace(1.0, 19.0, worker_count)
    y_positions = np.linspace(2.0, 28.0, worker_count)
    return np.column_stack([x_positions, y_positions]) + rng.normal(0.0, 0.05, (worker_count, 2))


def _worker_detections(
    rng: np.random.Generator,
    positions: NDArray[np.float64],
) -> list[LidarDetection]:
    detections: list[LidarDetection] = []
    order = list(range(len(positions)))
    rng.shuffle(order)
    for idx in order:
        noise = rng.normal(0.0, 0.03, 2)
        detections.append(
            LidarDetection(
                x=float(positions[idx, 0] + noise[0]),
                y=float(positions[idx, 1] + noise[1]),
                kind="worker",
            )
        )
    return detections


def _assign_tracks_to_truths(
    tracker: MultiObjectTracker,
    positions: NDArray[np.float64],
    max_distance_m: float,
) -> dict[int, int]:
    assignments: dict[int, int] = {}
    used_tracks: set[int] = set()
    for truth_id in range(len(positions)):
        best: tuple[float, int] | None = None
        truth_xy = positions[truth_id]
        for track in tracker.tracks:
            if track.track_id in used_tracks:
                continue
            distance_m = float(np.linalg.norm(track.xy - truth_xy))
            if distance_m <= max_distance_m and (best is None or distance_m < best[0]):
                best = (distance_m, track.track_id)
        if best is not None:
            assignments[truth_id] = best[1]
            used_tracks.add(best[1])
    return assignments


def _advance_workers(
    positions: NDArray[np.float64],
    velocities: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    return positions + velocities * dt


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _random_scheduler_goals(
    rng: np.random.Generator,
    goal_count: int,
    max_x: float = 20.0,
    max_y: float = 18.0,
) -> list[Point2D]:
    return [
        Point2D(
            x=float(rng.uniform(2.0, max_x)),
            y=float(rng.uniform(0.0, max_y)),
        )
        for _ in range(goal_count)
    ]


def _schedule_order_value(
    start: Pose2D,
    goals: list[Point2D],
    priorities: list[float],
    order: Sequence[int],
) -> float:
    scheduler = InspectionScheduler()
    cfg = scheduler.config
    value = 0.0
    position = len(goals)
    for depth, action in enumerate(order):
        origin_x = start.x if position == len(goals) else goals[position].x
        origin_y = start.y if position == len(goals) else goals[position].y
        travel_m = hypot(goals[action].x - origin_x, goals[action].y - origin_y)
        reward = cfg.inspection_reward * priorities[action] - cfg.travel_cost_per_m * travel_m
        value += (cfg.discount**depth) * reward
        position = action
    return value


def _scheduler_oracle_value(
    start: Pose2D,
    goals: list[Point2D],
    priorities: list[float],
) -> float:
    return max(
        _schedule_order_value(start, goals, priorities, order)
        for order in permutations(range(len(goals)))
    )


def _resource_scheduler_oracle_value(
    start: Pose2D,
    goals: list[Point2D],
    priorities: list[float],
    battery_budget_m: float,
    daylight_budget_s: float,
    config: SchedulerConfig,
) -> float:
    best = -config.low_battery_penalty * len(goals)
    for length in range(1, len(goals) + 1):
        for order in permutations(range(len(goals)), length):
            value = _resource_schedule_order_value(
                start,
                goals,
                priorities,
                order,
                battery_budget_m,
                daylight_budget_s,
                config,
            )
            if value is not None and value > best:
                best = value
    return best


def _resource_schedule_order_value(
    start: Pose2D,
    goals: list[Point2D],
    priorities: list[float],
    order: Sequence[int],
    battery_budget_m: float,
    daylight_budget_s: float,
    config: SchedulerConfig,
) -> float | None:
    value = 0.0
    position = len(goals)
    battery_remaining = battery_budget_m
    time_remaining = daylight_budget_s
    for depth, action in enumerate(order):
        origin_x = start.x if position == len(goals) else goals[position].x
        origin_y = start.y if position == len(goals) else goals[position].y
        travel_m = hypot(goals[action].x - origin_x, goals[action].y - origin_y)
        travel_s = travel_m / config.nominal_speed_mps + config.service_time_s
        if travel_m > battery_remaining + 1e-9 or travel_s > time_remaining + 1e-9:
            return None
        reward = config.inspection_reward * priorities[action] - config.travel_cost_per_m * travel_m
        value += (config.discount**depth) * reward
        battery_remaining -= travel_m
        time_remaining -= travel_s
        position = action
    dropped_goals = len(goals) - len(order)
    value += (config.discount ** len(order)) * (-config.low_battery_penalty * dropped_goals)
    return value


def percentile(values: Sequence[float], percentile_value: float) -> float:
    """Return a percentile for summary metrics."""

    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=float), percentile_value))


def _write_csv(rows: Sequence[Any], output: Path) -> None:
    if not rows:
        raise ValueError("Cannot write benchmark CSV with no rows")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
