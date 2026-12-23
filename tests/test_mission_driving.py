"""Driving, service, and worker avoidance behaviour of complete missions."""

from dataclasses import replace
from math import ceil, hypot
from unittest.mock import patch

import numpy as np
import pytest

from terrascout.plan.astar import GridAStarPlanner, PlannerConfig
from terrascout.runner.mission import ROUTE_SAMPLE_M, _sample_route, run_mission
from terrascout.scheduler.value_iteration import InspectionScheduler
from terrascout.sim.geometry import Point2D, Pose2D, distance
from terrascout.sim.rover import DifferentialDriveRover
from terrascout.sim.world import TREE_RADIUS_M, MovingAgent, OrchardWorld, ScenarioConfig

START = Pose2D(1.0, 0.8, 1.25)


def test_route_samples_keep_every_corner_and_the_total_length():
    corners = [Point2D(0, 0), Point2D(0, 1.05), Point2D(2, 1.05), Point2D(2.1, 1.05)]
    route = _sample_route(corners)
    assert all(corner in route for corner in corners)
    steps = [distance(a, b) for a, b in zip(route, route[1:])]
    assert max(steps) <= ROUTE_SAMPLE_M + 1e-9
    assert sum(steps) == pytest.approx(1.05 + 2 + 0.1)
    assert _sample_route([]) == []
    assert _sample_route([Point2D(1, 1)]) == [Point2D(1, 1)]


@pytest.mark.parametrize("planner_kind", ["grid", "hybrid"])
def test_lookahead_keeps_the_rover_moving_along_the_route(planner_kind):
    metrics = run_mission(seed=7, worker_count=0, planner_kind=planner_kind)
    assert metrics.status == "completed"
    driving_time_s = metrics.mission_time_s - 2.0 * metrics.total_rows
    # Stopping at each grid corner averaged about 0.5 m/s, and aiming at the sparse Hybrid A*
    # poses, which are 0.8 m apart, about 0.64 m/s.
    assert metrics.path_length_m / driving_time_s > 0.72


def test_default_step_limit_leaves_the_whole_daylight_budget():
    metrics = run_mission(
        seed=7,
        rows=30,
        max_goals=10,
        worker_count=0,
        battery_budget_m=700,
        daylight_budget_s=900,
    )
    assert metrics.status == "completed"
    assert metrics.mission_time_s > 180


def test_time_runs_out_as_daylight_and_not_as_a_step_limit():
    metrics = run_mission(worker_count=0, daylight_budget_s=60.01)
    assert metrics.status in {"daylight_exhausted", "partial_schedule"}
    metrics = run_mission(seed=7, worker_count=0, daylight_budget_s=60.01, dt=0.1, max_steps=20)
    assert metrics.status == "step_limit"
    assert metrics.mission_time_s == pytest.approx(2.0)


def test_service_timer_survives_pose_jitter_at_the_goal():
    """The timer used to restart whenever the estimate crossed the 0.45 m service radius."""

    from terrascout.runner import mission

    ticks_in_service = []
    original = mission._navigation_pose

    def jitter(pose_source, truth, particle, slam):
        pose = original(pose_source, truth, particle, slam)
        ticks_in_service.append(pose)
        shift = 0.08 if len(ticks_in_service) % 2 else -0.08
        return Pose2D(pose.x + shift, pose.y, pose.theta)

    with patch.object(mission, "_navigation_pose", jitter):
        metrics = run_mission(seed=7, worker_count=0, pose_source="truth", max_goals=1)
    assert metrics.status == "completed"
    forecast_s = 180.0 - metrics.forecast_daylight_remaining_s
    assert metrics.mission_time_s < forecast_s + 3.0


def test_schedule_forecast_is_close_to_the_executed_time():
    for seed in (7, 11, 19):
        metrics = run_mission(seed=seed, worker_count=0)
        assert metrics.status == "completed"
        forecast_s = 180.0 - metrics.forecast_daylight_remaining_s
        assert metrics.mission_time_s == pytest.approx(forecast_s, rel=0.15)


def test_rover_backs_away_from_a_worker_who_walks_into_it():
    original = OrchardWorld.__init__

    def worker_walks_at_the_start(self, config):
        original(self, config)
        self.workers = [MovingAgent(Point2D(1.6, 3.2), np.array([-0.06, -0.3]))]

    retreats = []
    with patch.object(OrchardWorld, "__init__", worker_walks_at_the_start):
        for seed in range(4):
            metrics = run_mission(seed=seed, worker_count=0, max_steps=400)
            assert metrics.worker_collisions == 0
            retreats.append(metrics.safety_retreats)
    assert max(retreats) > 0


@pytest.mark.parametrize("seed", [26, 125, 127])
def test_fine_grid_retry_leaves_a_narrow_start(seed):
    world = OrchardWorld(ScenarioConfig(worker_count=0, random_seed=seed))
    order = InspectionScheduler().plan_order(START, world.row_goals)
    goal = world.row_goals[order[0]]
    coarse = GridAStarPlanner(world, replace(PlannerConfig(), retry_resolution_m=None))
    assert coarse.plan(START, goal) == []
    planner = GridAStarPlanner(world)
    route = planner.plan(START, goal)
    assert route and distance(route[-1], goal) < 1e-9
    assert all(planner.segment_is_safe(a, b) for a, b in zip([START, *route], route))


def test_retry_resolution_is_validated():
    world = OrchardWorld(ScenarioConfig(worker_count=0))
    for value in (0.0, -0.2, float("nan")):
        with pytest.raises(ValueError):
            GridAStarPlanner(world, PlannerConfig(retry_resolution_m=value))


def test_workers_never_walk_through_trunks():
    for seed in range(5):
        world = OrchardWorld(ScenarioConfig(worker_count=4, random_seed=seed))
        for _ in range(ceil(60 / 0.05)):
            for worker in world.workers:
                gap = min(
                    hypot(tree.x - worker.position.x, tree.y - worker.position.y)
                    for tree in world.trees
                )
                assert gap >= worker.radius_m + TREE_RADIUS_M - 1e-6
            world.step_workers(0.05)


def test_bearings_stay_in_the_half_open_circle():
    world = OrchardWorld(ScenarioConfig(worker_count=1, random_seed=3))
    for heading in (-3.1, -1.5, 0.0, 1.5, 3.1):
        for detection in world.local_lidar_detections(Pose2D(8.0, 10.0, heading)):
            assert abs(detection.bearing_rad) <= np.pi


def test_metered_rover_never_exceeds_its_speed_limit():
    rover = DifferentialDriveRover(Pose2D(0, 0, 0))
    rover.command(9.0, 9.0)
    rover.step(0.05)
    assert distance(rover.pose, Point2D(0, 0)) < 0.1
