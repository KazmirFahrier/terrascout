# Mission integrity repairs

Author: Kazmir Fahrier

## Changes in version 0.3.0

Version 0.2.0 reported honest results, but they were weak: on seeds 0 to 99 only 56 of 100 default missions finished, 31 ran out of time, and 13 ended in contact with a worker. A review also found that several benchmarks could not have shown a failure. This version fixes the causes and the measurements. On the same hundred orchards 99 missions now finish, none runs out of time, and one ends in contact with a worker.

Settings were tuned on seeds 200 to 299 and checked on seeds 100 to 199. The published seeds were run again only after that. Their failures in version 0.2.0 were known, so they show the repair, while seeds 100 to 299 are the fairer estimate: 198 of 200 missions finished and two ended in contact with a worker.

### Driving

* The follower stopped at every corner of a grid route, because lookahead was limited to Hybrid A* samples. It now looks up to 1.5 m ahead on both kinds of route, sampled every 0.2 m, if the shortcut keeps 0.15 m of extra clearance. The median time of a completed mission went from 172 to 98 seconds.
* The two second service timer restarted whenever the pose estimate jittered across one radius. It happened in 97 of 100 missions. Service now starts within 0.35 m of the goal and continues within 0.60 m.
* A fixed limit of 3600 steps ended every mission after 180 simulated seconds, whatever its daylight budget. The limit now follows from the daylight budget, and `--max-steps` can lower it.
* A route search that fails on the 0.4 m grid is repeated on a 0.2 m grid. Without it the rover never left the start in seeds 26, 125, and 127.
* The scheduler forecast assumed 1.0 m/s. It now uses 0.8 m/s, the measured straight line speed including braking and turning. On seeds 0 to 99 the forecast averages 97.7 seconds and the completed missions 98.6 seconds.

### Safety

* A rover that stopped for a worker stayed where it was, and most contacts were workers walking into a parked rover. It now backs straight away from the nearest perceived worker at 0.6 m/s, if the known map leaves room and no other worker is in that direction.
* Simulated workers could walk through trunks. They now bounce off.
* The footprint guard no longer reports a stop for a rover that is not commanded to move.

### Estimation

* A new SLAM landmark had a fixed variance and no correlation with the pose. It now uses the Jacobians of the inverse measurement model. The initial covariance and the noise settings match the supplied start pose and the simulator's sensors more closely.
* Bearings are wrapped to plus or minus pi where the sensor reports them.
* Grid A* uses the exact diagonal cost, so its distance estimate never exceeds the true remaining cost.

### Benchmarks that could not fail

* The SLAM traversal drove in straight lines between waypoints and crossed about 38 trees per run. It also predicted from the exact wheel commands, so its error without any landmark updates was zero and it could not show that the landmarks help. The new route stays in the aisles and headlands, reports tree contacts, and uses slipping wheels, encoders, and a gyro. Without landmark updates the same sensors end about 47 m away from the true pose. With them the mean pose error on the way is 0.12 m. On this route the filter of version 0.2.0 averages 0.21 m, with a mean map error of 0.21 m instead of 0.08 m.
* All five planner cases started where Hybrid A* could not make a first move, so it returned the grid route and was compared with itself. The 200 new cases start from random poses, and the result names the method that found each route.
* Relocalization used wider filter settings than the missions and only small orchards, where the edge is always in view. The mission settings and a large orchard are now included. In the large one 16 of 60 poses end at the wrong tree or row.
* The control benchmark did not pass the measured speed to the controller, and it compared the heading with a direction that was no longer the direction to the goal. The reported 2 percent overshoot came from that.
* The default suite had five missions. It now has one hundred, in parallel processes.

### Computing time

* A Hybrid A* mission took 17 to 19 seconds on some hosted CI machines, above the 15 second limit of the runtime test. Three changes more than halve the time: segment checks skip trees outside the segment's bounding box, the particle filter works through one tree at a time in contiguous memory, and the SLAM filter no longer repeats its covariance cleanup or uses a singular value decomposition to judge small matrices.
* The complete reproduction was repeated after these changes. Every archived value except the time measurements and the provenance record is identical to the run before them.

### Known open points

* Contacts still happen. The rover only backs away along a straight line, so a tree row or the orchard boundary can stop it while the worker keeps coming, as in seeds 2 and 272. A worker can also approach through the blind wedge behind it.
* Hybrid A* does not help this rover. Its missions finish almost as often, 98 of the same hundred, but take 115 seconds instead of 98, because its routes are longer.
* The rover does not notice when its pose estimate is wrong, and the schedule is not revised after a delay.
* Missions use labeled observations without occlusion. The raw scan detector remains separate.
* Routes may pass between trees of the same row. Treating rows as walls would not fit the default time and distance budgets.
* The distance budget is metered from the simulator's true motion. A real rover would have to use its encoders.
* `inspected_rows` and `total_rows` keep their old names for compatibility, although they count goals.

## Changes in version 0.2.0

This part describes version 0.2.0 as it was released. Version 0.3.0 changed the lookahead, the runtime limits, and the SLAM benchmark described here.

The earlier mission could report success despite crossing tree trunks. Its collision counter only covered workers, and those workers were displaced away from the rover before evaluation. An unsuccessful route search could also return a direct path to the goal. Those behaviors invalidated the previous mission safety claims.

The repair uses one shared circular footprint definition. The independent evaluator checks each executed segment against tree bodies, relative worker motion, and orchard boundaries. It reports contact entries and contact ticks separately and terminates on contact. Workers in missions receive no avoidance pose. Their motion noise has its own random stream so sensor sampling does not change the worker trajectory.

Grid search now rejects diagonal corner cutting and returns an empty path for an unreachable goal. Inflation covers the rover, obstacle, tracking margin, and grid cell uncertainty. A physically clear pose can connect to the conservative grid only through a checked segment. Hybrid search checks intermediate segments and propagates failure from its grid fallback. The follower validates lookahead and proposed motion against the known map using its navigation estimate.

Orchards now have explicit two metre headlands. The old one metre headland left insufficient room for the newly modeled rover footprint and planner margin. `headland_m` is serialized in scenario files and saved mission traces. The renderer reconstructs the saved scenario instead of silently drawing the default orchard.

Navigation defaults to the particle estimate. The same synthetic local observations feed the estimators, mapper, tracker, and worker supervisor; global detections are formed through the selected pose. Simulated wheel encoders and IMU yaw rate drive motion prediction. Truth remains an explicit diagnostic pose source and the independent evaluation reference. There is no exact worker proximity override. The mission particle likelihood uses up to ten observations with a 0.10 m residual scale, accounting for the simulator's 0.02 m range noise and 0.4 degree bearing noise. Grid paths retain their corners, while dense hybrid lookahead adds a 0.15 m clearance reserve. These changes reduce pose drift and avoid cutting into the command guard's clearance buffer.

The selected estimator's error is reported as navigation error. Particle and SLAM errors have separate fields. A truth controlled baseline therefore reports zero selected pose error instead of displaying an unrelated particle error. The raw scan generator and trunk detector remain standalone modules, which is now explicit in the architecture and portfolio documentation.

Goal completion uses all requested candidate goals as its denominator. Dropped goals remain incomplete. An empty schedule does not report success. Each visited goal requires two seconds of service; legacy row field names are documented as goal counters. This does not measure crop sensing or row coverage.

Runtime distance, time, and modeled energy are charged from actual execution, with commands limited before the remaining budgets can be exceeded. Scheduler forecasts have separate names. Merely passing a charging station no longer adds energy. There is no automatic return to charging or reserve policy.

### Reproduction corrections

The localization module benchmark now draws a fresh frame for each observation update after initial scan matching. It remains a stationary, exact map experiment over ten poses. It does not establish moving accuracy.

Tracking reports detection recall and the number of prediction samples, and missing established identities reduce continuity. Prediction error remains conditional on matched tracks in ideal constant velocity scenes. Both planners now use the same geometric heading change measurement; negative reductions are retained. Neither sparse waypoint headings nor a grid fallback establish bounded curvature execution.

The standalone SLAM benchmark runs its controller at 20 Hz and observes every 0.75 seconds. Previously it also ran control at the observation interval. It still uses ideal command odometry and true pose for the traversal controller, so its mapping accuracy is separate from the estimated pose mission result.

Package metadata is centralized in `pyproject.toml`. A constrained dependency environment, Python 3.11 and 3.12 CI jobs, an installed wheel smoke test, strict JSON output, input validation, and retained test and benchmark artifacts make failures reproducible. Performance tests run without coverage instrumentation. The mission runtime guard is now 15 seconds to include service waits and the new evaluation work; this is a simulation throughput check, not a hardware deadline.

### Regression coverage

The tests include unreachable walls, blocked corners, blocked goals, full segment clearance, a worker crossing between samples, independent worker motion, missing or stale observations, invalid inputs, empty schedules, zero simulation steps, strict JSON, actual resource accounting, a forced tree contact, and protection against global truth detections entering the mission. Existing dense covariance equivalence checks remain in place for the optimized EKF updates.

The README links the archived local reference summary and describes all benchmark populations. CI retains fresh results for each published revision. A benchmark finishing is distinct from every mission meeting its completion target; incomplete runs and contact failures remain in the CSVs.

### Remaining limitations

This is a bounded simulation improvement, not evidence of production or field readiness. It lacks raw scan worker classification, occlusion and detection failure experiments in the mission, calibrated hardware interfaces, timestamp transport, certified emergency stopping, crop inspection sensing, SLAM derived planning maps, and guarantees of recovery from worker encounters or estimator drift. The exact scheduler's straight line resource model can be optimistic even though runtime limits are enforced.
