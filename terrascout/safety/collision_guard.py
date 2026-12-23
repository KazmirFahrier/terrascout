"""Command-level safety supervisor for moving field workers."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, isfinite, sin

from terrascout.sim.geometry import Point2D, Pose2D
from terrascout.sim.world import LidarDetection


@dataclass(frozen=True)
class SafetyDecision:
    """Wheel command after safety supervision."""

    left_mps: float
    right_mps: float
    scale: float
    min_clearance_m: float
    intervened: bool
    stopped: bool


class SafetySupervisor:
    """Slow or stop the rover when perceived workers are too close."""

    def __init__(
        self,
        stop_radius_m: float = 1.25,
        slow_radius_m: float = 2.4,
        retreat_speed_mps: float = 0.6,
    ) -> None:
        if stop_radius_m <= 0.0 or slow_radius_m <= stop_radius_m:
            raise ValueError("Expected 0 < stop_radius_m < slow_radius_m")
        if not isfinite(retreat_speed_mps) or retreat_speed_mps < 0.0:
            raise ValueError("Retreat speed must be finite and nonnegative")
        self.stop_radius_m = stop_radius_m
        self.slow_radius_m = slow_radius_m
        self.retreat_speed_mps = retreat_speed_mps

    def supervise(
        self,
        pose: Pose2D,
        left_mps: float,
        right_mps: float,
        worker_detections: list[LidarDetection],
        predicted_workers: list[tuple[int, float, float]],
        observation_age_s: float | None = None,
    ) -> SafetyDecision:
        """Scale wheel commands based on perceived and predicted worker clearance."""

        worker_points = [Point2D(det.x, det.y) for det in worker_detections if det.kind == "worker"]
        worker_points.extend(Point2D(x, y) for _, x, y in predicted_workers)
        min_clearance = min(
            (hypot(point.x - pose.x, point.y - pose.y) for point in worker_points),
            default=float("inf"),
        )
        fresh = (
            observation_age_s is not None
            and isfinite(observation_age_s)
            and 0.0 <= observation_age_s <= 0.25
        )
        valid = all(isfinite(value) for value in (pose.x, pose.y, pose.theta, left_mps, right_mps))
        valid = valid and all(isfinite(point.x) and isfinite(point.y) for point in worker_points)
        scale = self._scale_for_clearance(min_clearance) if fresh and valid else 0.0
        return SafetyDecision(
            left_mps=left_mps * scale if scale else 0.0,
            right_mps=right_mps * scale if scale else 0.0,
            scale=scale,
            min_clearance_m=min_clearance,
            intervened=scale < 0.999,
            stopped=scale == 0.0,
        )

    def retreat(
        self,
        pose: Pose2D,
        worker_detections: list[LidarDetection],
        predicted_workers: list[tuple[int, float, float]],
    ) -> tuple[float, float]:
        """Return equal wheel speeds that open the distance to the nearest perceived worker.

        A parked rover was still walked into. The rover drives straight ahead or straight back,
        whichever leads away, and stays put if that would approach another worker in the slow
        zone. It cannot see a person in the blind wedge behind it. The caller must still check
        the motion against the known map.
        """

        offsets = [(det.x - pose.x, det.y - pose.y) for det in worker_detections if det.kind == "worker"]
        offsets.extend((x - pose.x, y - pose.y) for _, x, y in predicted_workers)
        nearby = [offset for offset in offsets if hypot(*offset) < self.slow_radius_m]
        if not nearby:
            return 0.0, 0.0
        ahead = [dx * cos(pose.theta) + dy * sin(pose.theta) for dx, dy in nearby]
        nearest = min(range(len(nearby)), key=lambda index: hypot(*nearby[index]))
        direction = -1.0 if ahead[nearest] > 0.0 else 1.0
        if any(direction * distance_m > 0.0 for distance_m in ahead):
            return 0.0, 0.0
        speed = direction * self.retreat_speed_mps
        return speed, speed

    def _scale_for_clearance(self, clearance_m: float) -> float:
        if clearance_m <= self.stop_radius_m:
            return 0.0
        if clearance_m >= self.slow_radius_m:
            return 1.0
        return (clearance_m - self.stop_radius_m) / (self.slow_radius_m - self.stop_radius_m)
