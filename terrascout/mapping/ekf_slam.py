"""EKF-SLAM with range/bearing tree landmarks.

The implementation is deliberately compact: the state is
`[x, y, theta, l0_x, l0_y, ...]`, landmarks are associated by nearest predicted
position, and new landmarks are appended online. It gives TerraScout a real
state/covariance SLAM back end without pulling in a heavyweight robotics
framework.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, hypot, sin

import numpy as np
from numpy.typing import NDArray

from terrascout.sim.geometry import Point2D, Pose2D, wrap_angle
from terrascout.sim.world import LocalLidarDetection


@dataclass(frozen=True)
class EkfSlamConfig:
    """Noise and association settings for EKF-SLAM."""

    # Per 0.05 s tick. Together with the measurement noise these keep the claimed uncertainty
    # close to the real error (NEES) with the simulator's slip, encoder, and gyro errors.
    motion_linear_sigma: float = 0.006
    motion_angular_sigma: float = 0.002
    range_sigma: float = 0.03
    bearing_sigma: float = 0.01
    association_gate_m: float = 0.8
    mahalanobis_gate: float = 9.21
    innovation_gate: float = 1.5
    max_landmarks: int = 160
    max_updates_per_scan: int = 16
    # The start pose is supplied, so the map frame is known almost exactly.
    initial_position_sigma_m: float = 0.01
    initial_heading_sigma_rad: float = 0.005


class EkfSlam:
    """Small EKF-SLAM estimator for orchard tree landmarks."""

    def __init__(self, initial_pose: Pose2D, config: EkfSlamConfig | None = None) -> None:
        self.config = config or EkfSlamConfig()
        self.mean = np.array([initial_pose.x, initial_pose.y, initial_pose.theta], dtype=float)
        self.covariance = np.diag(
            [
                self.config.initial_position_sigma_m**2,
                self.config.initial_position_sigma_m**2,
                self.config.initial_heading_sigma_rad**2,
            ]
        ).astype(float)
        self.landmark_observations: list[int] = []

    @property
    def pose(self) -> Pose2D:
        """Current robot pose estimate."""

        return Pose2D(float(self.mean[0]), float(self.mean[1]), float(self.mean[2]))

    @property
    def landmark_count(self) -> int:
        return (len(self.mean) - 3) // 2

    def landmarks(self) -> list[Point2D]:
        """Return landmark means as points."""

        return [
            Point2D(float(self.mean[3 + 2 * idx]), float(self.mean[4 + 2 * idx]))
            for idx in range(self.landmark_count)
        ]

    def predict(self, linear_mps: float, angular_rps: float, dt: float) -> None:
        """EKF motion prediction for a unicycle model."""

        theta = float(self.mean[2])
        theta_mid = theta + 0.5 * angular_rps * dt
        self.mean[0] += linear_mps * cos(theta_mid) * dt
        self.mean[1] += linear_mps * sin(theta_mid) * dt
        self.mean[2] = wrap_angle(float(self.mean[2] + angular_rps * dt))

        motion_jacobian = np.array(
            [-linear_mps * sin(theta_mid) * dt, linear_mps * cos(theta_mid) * dt]
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            # G differs from identity only at (0, 2) and (1, 2). Apply
            # G P G.T directly, preserving all robot/landmark cross covariance.
            predicted = self.covariance.copy()
            predicted[:2, :] += motion_jacobian[:, None] * self.covariance[2, :]
            predicted[:, :2] += predicted[:, 2, None] * motion_jacobian[None, :]
            predicted[0, 0] += self.config.motion_linear_sigma**2
            predicted[1, 1] += self.config.motion_linear_sigma**2
            predicted[2, 2] += self.config.motion_angular_sigma**2
            self.covariance = predicted
        self._stabilize_covariance()

    def update(self, detections: list[LocalLidarDetection]) -> None:
        """Associate and update tree detections."""

        update_count = 0
        for detection in detections:
            if detection.kind != "tree":
                continue
            landmark_index = self._associate(detection)
            if landmark_index is None:
                self._append_landmark(detection)
            else:
                self._update_landmark(landmark_index, detection)
            update_count += 1
            if update_count >= self.config.max_updates_per_scan:
                break

    def _associate(self, detection: LocalLidarDetection) -> int | None:
        if self.landmark_count == 0:
            return None
        observed = self._detection_to_global(detection)
        best_index: int | None = None
        best_distance = float("inf")
        best_mahalanobis = float("inf")
        offsets = np.abs(self.mean[3:].reshape(-1, 2) - observed)
        nearby = np.flatnonzero((offsets <= self.config.association_gate_m).all(axis=1))
        for idx in map(int, nearby):
            distance_m = hypot(offsets[idx, 0], offsets[idx, 1])
            if distance_m > self.config.association_gate_m:
                continue
            measurement = self._measurement_terms(idx, detection, full_jacobian=False)
            if measurement is None:
                continue
            innovation, h, covariance_indices = measurement
            mahalanobis = self._mahalanobis_distance(innovation, h, covariance_indices)
            if mahalanobis is None:
                continue
            if mahalanobis < best_mahalanobis:
                best_index = idx
                best_distance = distance_m
                best_mahalanobis = mahalanobis
            elif mahalanobis == best_mahalanobis and distance_m < best_distance:
                best_index = idx
                best_distance = distance_m

        return best_index if best_mahalanobis <= self.config.mahalanobis_gate else None

    def _append_landmark(self, detection: LocalLidarDetection) -> None:
        if self.landmark_count >= self.config.max_landmarks:
            return
        # g(pose, z) places the landmark. Its Jacobians carry both the pose uncertainty and the
        # measurement noise into the new block, and correlate the landmark with the whole state.
        heading = float(self.mean[2] + detection.bearing_rad)
        pose_jacobian = np.array(
            [
                [1.0, 0.0, -detection.range_m * sin(heading)],
                [0.0, 1.0, detection.range_m * cos(heading)],
            ]
        )
        measurement_jacobian = np.array(
            [
                [cos(heading), -detection.range_m * sin(heading)],
                [sin(heading), detection.range_m * cos(heading)],
            ]
        )
        landmark_xy = self._detection_to_global(detection)
        old_n = len(self.mean)
        self.mean = np.concatenate([self.mean, landmark_xy])

        cross_covariance = pose_jacobian @ self.covariance[:3, :]
        new_covariance = np.zeros((old_n + 2, old_n + 2), dtype=float)
        new_covariance[:old_n, :old_n] = self.covariance
        new_covariance[old_n:, :old_n] = cross_covariance
        new_covariance[:old_n, old_n:] = cross_covariance.T
        new_covariance[old_n:, old_n:] = (
            pose_jacobian @ self.covariance[:3, :3] @ pose_jacobian.T
            + measurement_jacobian @ self._measurement_noise() @ measurement_jacobian.T
        )
        self.covariance = new_covariance
        self._stabilize_covariance()
        self.landmark_observations.append(1)

    def _update_landmark(self, landmark_index: int, detection: LocalLidarDetection) -> None:
        measurement = self._measurement_terms(landmark_index, detection, full_jacobian=True)
        if measurement is None:
            return
        innovation, h, _covariance_indices = measurement
        if (
            abs(float(innovation[0])) > self.config.innovation_gate
            or abs(float(innovation[1])) > self.config.innovation_gate
        ):
            return
        measurement_noise = self._measurement_noise()
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            innovation_covariance = h @ self.covariance @ h.T + measurement_noise
        if (
            not np.all(np.isfinite(innovation_covariance))
            or not _well_conditioned(innovation_covariance)
        ):
            return
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            kalman_gain = self.covariance @ h.T @ np.linalg.inv(innovation_covariance)
        if not np.all(np.isfinite(kalman_gain)):
            return
        kalman_gain = np.clip(kalman_gain, -5.0, 5.0)
        self.mean = self.mean + kalman_gain @ innovation
        self.mean[2] = wrap_angle(float(self.mean[2]))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            # Only robot pose and the observed landmark appear in H. The
            # clipped Joseph projection therefore differs from identity in
            # these five columns only; apply it in quadratic time.
            indices = [0, 1, 2, 3 + 2 * landmark_index, 4 + 2 * landmark_index]
            identity_columns = np.zeros((len(self.mean), len(indices)))
            identity_columns[indices, np.arange(len(indices))] = 1.0
            delta = (
                np.clip(identity_columns - kalman_gain @ h[:, indices], -5.0, 5.0)
                - identity_columns
            )
            projected = self.covariance + delta @ self.covariance[indices, :]
            self.covariance = (
                projected + projected[:, indices] @ delta.T
                + kalman_gain @ measurement_noise @ kalman_gain.T
            )
        self._stabilize_covariance()
        self.landmark_observations[landmark_index] += 1

    def _measurement_terms(
        self,
        landmark_index: int,
        detection: LocalLidarDetection,
        full_jacobian: bool,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], list[int] | None] | None:
        landmark_offset = 3 + 2 * landmark_index
        dx = float(self.mean[landmark_offset] - self.mean[0])
        dy = float(self.mean[landmark_offset + 1] - self.mean[1])
        q = max(dx * dx + dy * dy, 1e-9)
        if q < 0.01:
            return None
        predicted_range = q**0.5
        predicted_bearing = wrap_angle(atan2(dy, dx) - float(self.mean[2]))
        innovation = np.array(
            [
                detection.range_m - predicted_range,
                wrap_angle(detection.bearing_rad - predicted_bearing),
            ],
            dtype=float,
        )
        if (
            not np.all(np.isfinite(innovation))
            or abs(float(innovation[0])) > self.config.innovation_gate
            or abs(float(innovation[1])) > self.config.innovation_gate
        ):
            return None

        covariance_indices = [0, 1, 2, landmark_offset, landmark_offset + 1]
        if full_jacobian:
            h = np.zeros((2, len(self.mean)), dtype=float)
            robot_x = 0
            robot_y = 1
            robot_theta = 2
            landmark_x = landmark_offset
            landmark_y = landmark_offset + 1
        else:
            h = np.zeros((2, len(covariance_indices)), dtype=float)
            robot_x = 0
            robot_y = 1
            robot_theta = 2
            landmark_x = 3
            landmark_y = 4
        sqrt_q = q**0.5
        h[0, robot_x] = -dx / sqrt_q
        h[0, robot_y] = -dy / sqrt_q
        h[0, landmark_x] = dx / sqrt_q
        h[0, landmark_y] = dy / sqrt_q
        h[1, robot_x] = dy / q
        h[1, robot_y] = -dx / q
        h[1, robot_theta] = -1.0
        h[1, landmark_x] = -dy / q
        h[1, landmark_y] = dx / q
        return innovation, h, None if full_jacobian else covariance_indices

    def _mahalanobis_distance(
        self,
        innovation: NDArray[np.float64],
        h: NDArray[np.float64],
        covariance_indices: list[int] | None,
    ) -> float | None:
        measurement_noise = self._measurement_noise()
        covariance = (
            self.covariance
            if covariance_indices is None
            else self.covariance[np.ix_(covariance_indices, covariance_indices)]
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            innovation_covariance = h @ covariance @ h.T + measurement_noise
        if (
            not np.all(np.isfinite(innovation_covariance))
            or not _well_conditioned(innovation_covariance)
        ):
            return None
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            weighted = np.linalg.solve(innovation_covariance, innovation)
        if not np.all(np.isfinite(weighted)):
            return None
        return float(innovation.T @ weighted)

    def _measurement_noise(self) -> NDArray[np.float64]:
        return np.diag([self.config.range_sigma**2, self.config.bearing_sigma**2])

    def _detection_to_global(self, detection: LocalLidarDetection) -> NDArray[np.float64]:
        theta = float(self.mean[2] + detection.bearing_rad)
        return np.array(
            [
                self.mean[0] + detection.range_m * cos(theta),
                self.mean[1] + detection.range_m * sin(theta),
            ],
            dtype=float,
        )

    def _stabilize_covariance(self) -> None:
        covariance = np.clip(self.covariance, -100.0, 100.0)
        if np.isnan(covariance).any():
            covariance = np.nan_to_num(covariance, nan=0.0)
        covariance = covariance + covariance.T
        covariance *= 0.5
        np.fill_diagonal(covariance, np.clip(np.diag(covariance), 1e-8, 100.0))
        self.covariance = covariance


def _well_conditioned(matrix: NDArray[np.float64], limit: float = 1e10) -> bool:
    """Whether a symmetric 2x2 matrix is positive definite with a bounded condition number."""

    a, b, d = float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[1, 1])
    centre, radius = 0.5 * (a + d), hypot(0.5 * (a - d), b)
    smallest = centre - radius
    return smallest > 0.0 and centre + radius <= limit * smallest
