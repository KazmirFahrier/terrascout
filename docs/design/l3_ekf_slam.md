# L3 EKF-SLAM Design Note

## Purpose

L3 builds an online tree-landmark map while estimating rover pose. TerraScout uses a compact
EKF-SLAM state because the simulated orchard landmarks are point-like tree trunks and the current
mission lengths fit comfortably in memory.

Implementation: `terrascout/mapping/ekf_slam.py` and `terrascout/mapping/trunks.py`

Benchmark: `benchmarks/slam_benchmark.py`

## State

The joint state is:

```text
mu = [x, y, theta, l0_x, l0_y, l1_x, l1_y, ...]^T
Sigma = joint covariance over robot pose and landmarks
```

Each landmark is a 2D tree-trunk point in the global frame.

## Trunk Detector

The simulator emits full 270-degree / 0.5-degree lidar scans. The trunk detector converts finite
scan returns into rover-frame points, splits contiguous returns into local clusters, then fits a
circle to each cluster using deterministic three-point RANSAC plus a least-squares refinement over
the inliers.

Accepted detections must satisfy:

```text
min_cluster_points <= cluster_size
min_radius_m <= fitted_radius <= max_radius_m
inlier_count >= min_inliers
|distance(point, center) - radius| <= inlier_tolerance_m
```

The fitted center is converted back into a range/bearing `tree` detection for mapping and SLAM:

```text
range = sqrt(center_x^2 + center_y^2)
bearing = atan2(center_y, center_x)
```

RANSAC model enumeration is capped with deterministic sampled triples so long orchard-edge clusters
cannot dominate benchmark runtime.

## Prediction Model

The robot pose uses midpoint unicycle integration:

```text
theta_mid = theta + 0.5 * omega * dt
x' = x + v * cos(theta_mid) * dt
y' = y + v * sin(theta_mid) * dt
theta' = wrap(theta + omega * dt)
```

The Jacobian `G` is identity except for the pose block:

```text
d x' / d theta = -v * sin(theta_mid) * dt
d y' / d theta =  v * cos(theta_mid) * dt
```

Covariance propagation:

```text
Sigma' = G Sigma G^T + R
```

where `R` only affects the robot pose dimensions.

## Measurement Model

For landmark `l_j`:

```text
dx = l_j_x - x
dy = l_j_y - y
q = dx^2 + dy^2
range_hat = sqrt(q)
bearing_hat = wrap(atan2(dy, dx) - theta)
```

Innovation:

```text
nu = [range_measured - range_hat,
      wrap(bearing_measured - bearing_hat)]
```

The measurement Jacobian has non-zero entries only in the robot pose and selected landmark
columns:

```text
d range / d x       = -dx / sqrt(q)
d range / d y       = -dy / sqrt(q)
d range / d l_x     =  dx / sqrt(q)
d range / d l_y     =  dy / sqrt(q)
d bearing / d x     =  dy / q
d bearing / d y     = -dx / q
d bearing / d theta = -1
d bearing / d l_x   = -dy / q
d bearing / d l_y   =  dx / q
```

Kalman update:

```text
S = H Sigma H^T + Q
K = Sigma H^T S^-1
mu = mu + K nu
Sigma = (I - K H) Sigma (I - K H)^T + K Q K^T
```

The Joseph-form covariance update is used for better numerical stability.

## Landmark Association

TerraScout converts each range/bearing detection to a global point using the current pose estimate
and first applies a Euclidean pre-gate. Candidate landmarks then compete using the Mahalanobis
distance of the range/bearing innovation:

```text
d_M = nu^T S^-1 nu
S = H Sigma H^T + Q
```

The lowest-distance candidate is accepted only when `d_M <= mahalanobis_gate`. Otherwise, a new
landmark is appended until `max_landmarks` is reached.

A new landmark is placed with the inverse measurement model:

```text
phi = theta + bearing
l = [x + range * cos(phi), y + range * sin(phi)]
```

Its covariance must carry the pose uncertainty and the measurement noise, and it must be
correlated with everything the pose is correlated with:

```text
G_x = d l / d pose         = [[1, 0, -range * sin(phi)], [0, 1, range * cos(phi)]]
G_z = d l / d (range, bearing) = [[cos(phi), -range * sin(phi)], [sin(phi), range * cos(phi)]]

Sigma_ll = G_x Sigma_xx G_x^T + G_z Q G_z^T
Sigma_l,state = G_x Sigma_x,state
```

Versions before 0.3.0 used a fixed variance of 0.5 square metres and no correlation. The filter
then treated a tree and the pose it was seen from as independent and learned from the same error
twice.

Innovations larger than the configured gate or Mahalanobis threshold are rejected to avoid
corrupting the map with row aliases or worker detections.

## Pseudocode

```text
function predict(v, omega, dt):
    propagate robot pose with midpoint unicycle model
    build Jacobian G
    Sigma = G Sigma G^T + R

function update(detections):
    for tree detection in scan:
        landmark = best Mahalanobis-gated landmark
        if no landmark:
            append landmark with the inverse model, its Jacobians, and cross-covariance
        else:
            compute range/bearing innovation
            if innovation inside gate and Mahalanobis distance inside gate:
                apply EKF update
```

## Acceptance Evidence

The SLAM benchmark drives a serpentine through four aisles of a 12 by 30 tree orchard and changes
aisles in the headland. The rover slips by 4 percent, and the filter predicts from the simulated
wheel encoders and gyro. The controller follows the true pose, so the result measures mapping and
not driving. The benchmark reports pose error along the way and at the end, map error, the drift
of the same sensors without landmark updates, tree contacts (which must be zero), and the
normalized estimation error squared:

```text
NEES = e^T Sigma_pose^-1 e,   e = [x_est - x, y_est - y, wrap(theta_est - theta)]
```

A filter whose claimed uncertainty matches its real error averages 3 for three pose states. It is
sampled at every tick, because most ticks have no update and a sample taken only after updates
would exaggerate it.

The noise settings are `0.006 m` and `0.002 rad` of motion noise per tick and `0.03 m` and
`0.01 rad` of measurement noise. The simulator's true measurement noise is 0.02 m and 0.007 rad.
They were chosen on seeds 101 to 104, which the benchmark does not use. The earlier, larger values
with the corrected initialization gave an average NEES near 0.05, which is a filter that claims
far more uncertainty than it has.

## References

- Durrant-Whyte and Bailey, Simultaneous Localization and Mapping, Parts I and II.
- Thrun, Burgard, and Fox, Probabilistic Robotics, EKF-SLAM.
