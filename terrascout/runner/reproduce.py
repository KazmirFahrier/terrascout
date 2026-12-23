"""Single-command reproduction workflow for TerraScout."""

from __future__ import annotations

import argparse
import json
import platform
import hashlib
from importlib.metadata import version
import subprocess
from dataclasses import asdict
from pathlib import Path
from statistics import median
from typing import Any

from terrascout.eval.benchmarks import (
    ControlBenchmarkRow,
    EndToEndBenchmarkRow,
    LocalizationBenchmarkRow,
    PlannerBenchmarkRow,
    RELOCALIZATION_SUCCESS_M,
    ResourceSchedulerBenchmarkRow,
    SchedulerBenchmarkRow,
    SlamBenchmarkRow,
    StressSummaryRow,
    TrackingBenchmarkRow,
    run_mission_benchmark,
    run_control_benchmark,
    run_end_to_end_benchmark,
    run_localization_benchmark,
    run_planner_benchmark,
    run_resource_scheduler_benchmark,
    run_scheduler_benchmark,
    run_slam_benchmark,
    run_stress_benchmark,
    run_tracking_benchmark,
)
from terrascout.runner.mission import MissionMetrics, run_mission, write_metrics_csv
from terrascout.viz.render import render_animation, render_trace


def run_reproduce(
    artifacts_dir: Path = Path("artifacts"),
    seed: int = 7,
    generate_gif: bool = True,
    jobs: int | None = None,
) -> dict[str, Any]:
    """Run the demo, render outputs, benchmarks, and write a summary JSON."""

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    trace_path = artifacts_dir / "mission_trace.json"
    png_path = artifacts_dir / "mission_trace.png"
    gif_path = artifacts_dir / "mission_trace.gif"
    mission_csv_path = artifacts_dir / "mission_metrics.csv"

    mission = run_mission(seed=seed, trace_path=trace_path)
    write_metrics_csv([mission], mission_csv_path)
    render_trace(trace_path, png_path, seed=seed)
    outputs = {
        "mission_trace_json": trace_path,
        "mission_trace_png": png_path,
        "mission_metrics_csv": mission_csv_path,
    }
    if generate_gif:
        render_animation(trace_path, gif_path, seed=seed)
        outputs["mission_trace_gif"] = gif_path

    mission_rows = run_mission_benchmark(artifacts_dir / "benchmark.csv", jobs=jobs)
    control_rows = run_control_benchmark(artifacts_dir / "control_benchmark.csv")
    tracking_rows = run_tracking_benchmark(artifacts_dir / "tracking_benchmark.csv")
    localization_rows = run_localization_benchmark(
        artifacts_dir / "localization_benchmark.csv", jobs=jobs
    )
    scheduler_rows = run_scheduler_benchmark(artifacts_dir / "scheduler_benchmark.csv")
    resource_scheduler_rows = run_resource_scheduler_benchmark(
        artifacts_dir / "resource_scheduler_benchmark.csv"
    )
    planner_rows = run_planner_benchmark(artifacts_dir / "planner_benchmark.csv", jobs=jobs)
    slam_rows = run_slam_benchmark(artifacts_dir / "slam_benchmark.csv", jobs=jobs)
    end_to_end_rows = run_end_to_end_benchmark(
        artifacts_dir / "end_to_end_benchmark.csv", jobs=jobs
    )
    stress_rows = run_stress_benchmark(
        detail_output=artifacts_dir / "stress_benchmark_detail.csv",
        summary_output=artifacts_dir / "stress_benchmark_summary.csv",
        jobs=jobs,
    )

    summary = build_reproduce_summary(
        artifacts_dir=artifacts_dir,
        mission=mission,
        mission_rows=mission_rows,
        control_rows=control_rows,
        tracking_rows=tracking_rows,
        localization_rows=localization_rows,
        scheduler_rows=scheduler_rows,
        resource_scheduler_rows=resource_scheduler_rows,
        planner_rows=planner_rows,
        slam_rows=slam_rows,
        end_to_end_rows=end_to_end_rows,
        stress_rows=stress_rows,
        outputs=outputs,
    )
    source_root = Path(__file__).resolve().parents[2]
    fingerprint = hashlib.sha256()
    for source in sorted((source_root / "terrascout").rglob("*.py")):
        fingerprint.update(str(source.relative_to(source_root)).encode())
        fingerprint.update(source.read_bytes())
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(source_root), "status", "--porcelain"], text=True
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = "unavailable", None
    summary["provenance"] = {
        "git_revision": revision,
        "source_sha256": fingerprint.hexdigest(),
        "working_tree_dirty": dirty,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": version("numpy"),
        "matplotlib": version("matplotlib"),
        "observation_model": mission.observation_model,
        "worker_behavior": mission.worker_behavior,
    }
    summary_path = artifacts_dir / "reproduce_summary.json"
    summary["outputs"]["reproduce_summary_json"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def build_reproduce_summary(
    artifacts_dir: Path,
    mission: MissionMetrics,
    mission_rows: list[MissionMetrics],
    control_rows: list[ControlBenchmarkRow],
    tracking_rows: list[TrackingBenchmarkRow],
    localization_rows: list[LocalizationBenchmarkRow],
    scheduler_rows: list[SchedulerBenchmarkRow],
    resource_scheduler_rows: list[ResourceSchedulerBenchmarkRow],
    planner_rows: list[PlannerBenchmarkRow],
    slam_rows: list[SlamBenchmarkRow],
    end_to_end_rows: list[EndToEndBenchmarkRow],
    stress_rows: list[StressSummaryRow],
    outputs: dict[str, Path],
) -> dict[str, Any]:
    """Build the reviewer-facing JSON summary for a reproduce run."""

    small_rows = [row for row in localization_rows if row.layout == "small"]
    large_rows = [row for row in localization_rows if row.layout == "large"]
    hybrid_rows = [row for row in planner_rows if row.planner == "hybrid_astar"]
    own_route_cases = {
        (row.seed, row.case) for row in hybrid_rows if row.outcome in {"connector", "search"}
    }
    completed_times = [row.mission_time_s for row in mission_rows if row.status == "completed"]
    return {
        "artifacts_dir": str(artifacts_dir),
        "mission": asdict(mission),
        "benchmark_summary": {
            "mission_runs": len(mission_rows),
            "mission_mean_success_rate": _mean([row.success_rate for row in mission_rows]),
            "mission_total_collisions": sum(row.collisions for row in mission_rows),
            "mission_tree_collisions": sum(row.tree_collisions for row in mission_rows),
            "mission_status_counts": {
                status: sum(row.status == status for row in mission_rows)
                for status in sorted({row.status for row in mission_rows})
            },
            "mission_completed_runs": sum(row.status == "completed" for row in mission_rows),
            "mission_median_completed_time_s": median(completed_times) if completed_times else 0.0,
            "mission_mean_pose_error_m": _mean(
                [row.mean_localization_error_m for row in mission_rows]
            ),
            "control_max_cross_track_error_m": max(
                (row.max_cross_track_error_m for row in control_rows),
                default=0.0,
            ),
            "control_max_heading_settle_time_s": max(
                (row.heading_settle_time_s for row in control_rows),
                default=0.0,
            ),
            "control_max_heading_overshoot_fraction": max(
                (row.heading_overshoot_fraction for row in control_rows),
                default=0.0,
            ),
            "tracking_mean_prediction_error_m": _mean(
                [row.mean_prediction_error_m for row in tracking_rows]
            ),
            "tracking_mean_detection_recall": _mean(
                [row.detection_recall for row in tracking_rows]
            ),
            "tracking_mean_association_accuracy": _mean(
                [row.association_accuracy for row in tracking_rows]
            ),
            "localization_poses": len(small_rows),
            "localization_mean_pose_error_m": _mean([row.final_pose_error_m for row in small_rows]),
            "localization_p95_pose_error_m": _percentile(
                [row.final_pose_error_m for row in small_rows],
                95,
            ),
            "localization_large_poses": len(large_rows),
            "localization_large_successes": sum(
                row.final_pose_error_m <= RELOCALIZATION_SUCCESS_M for row in large_rows
            ),
            "localization_large_max_error_m": max(
                (row.final_pose_error_m for row in large_rows), default=0.0
            ),
            "localization_max_prior_position_error_m": max(
                (row.prior_position_error_m for row in localization_rows),
                default=0.0,
            ),
            "localization_max_prior_heading_error_deg": max(
                (row.prior_heading_error_deg for row in localization_rows),
                default=0.0,
            ),
            "scheduler_max_optimality_gap_percent": max(
                (row.optimality_gap_percent for row in scheduler_rows),
                default=0.0,
            ),
            "scheduler_max_wall_time_ms": max(
                (row.wall_time_ms for row in scheduler_rows),
                default=0.0,
            ),
            "resource_scheduler_layouts": len(resource_scheduler_rows),
            "resource_scheduler_max_optimality_gap_percent": max(
                (row.optimality_gap_percent for row in resource_scheduler_rows),
                default=0.0,
            ),
            "resource_scheduler_max_wall_time_ms": max(
                (row.wall_time_ms for row in resource_scheduler_rows),
                default=0.0,
            ),
            "planner_mean_wall_time_ms": {
                "grid_astar": _mean(
                    [row.wall_time_ms for row in planner_rows if row.planner == "grid_astar"]
                ),
                "hybrid_astar": _mean([row.wall_time_ms for row in hybrid_rows]),
            },
            "planner_cases": len(hybrid_rows),
            "planner_own_route_cases": len(own_route_cases),
            "planner_grid_fallback_cases": sum(
                row.outcome == "grid_fallback" for row in hybrid_rows
            ),
            # Fallback cases return the grid route, so they cannot show a difference.
            "planner_mean_steering_reduction_percent": _planner_steering_reduction(
                [row for row in planner_rows if (row.seed, row.case) in own_route_cases]
            ),
            "slam_mean_landmarks": _mean([row.landmark_count for row in slam_rows]),
            "slam_mean_pose_error_m": _mean([row.final_pose_error_m for row in slam_rows]),
            "slam_mean_landmark_error_m": _mean([row.mean_landmark_error_m for row in slam_rows]),
            "slam_p95_landmark_error_m": _mean([row.p95_landmark_error_m for row in slam_rows]),
            "slam_mean_traversal_pose_error_m": _mean([row.mean_pose_error_m for row in slam_rows]),
            "slam_max_traversal_pose_error_m": max(
                (row.max_pose_error_m for row in slam_rows), default=0.0
            ),
            "slam_mean_dead_reckoning_error_m": _mean(
                [row.dead_reckoning_error_m for row in slam_rows]
            ),
            "slam_mean_nees": _mean([row.mean_nees for row in slam_rows]),
            "slam_completed_routes": sum(row.route_completed for row in slam_rows),
            "slam_runs": len(slam_rows),
            "slam_tree_contacts": sum(row.tree_contacts for row in slam_rows),
            "end_to_end_runs": len(end_to_end_rows),
            "end_to_end_rows": max((row.rows for row in end_to_end_rows), default=0),
            "end_to_end_priority_goals": max(
                (row.priority_goals for row in end_to_end_rows),
                default=0,
            ),
            "end_to_end_mean_success_rate": _mean([row.success_rate for row in end_to_end_rows]),
            "end_to_end_min_success_rate": min(
                (row.success_rate for row in end_to_end_rows),
                default=0.0,
            ),
            "end_to_end_min_completed_goals": min(
                (row.inspected_goals for row in end_to_end_rows), default=0
            ),
            "end_to_end_completed_runs": sum(row.status == "completed" for row in end_to_end_rows),
            "end_to_end_pose_sources": sorted({row.pose_source for row in end_to_end_rows}),
            "end_to_end_total_collisions": sum(row.collisions for row in end_to_end_rows),
            "end_to_end_mean_pose_error_m": _mean(
                [row.mean_localization_error_m for row in end_to_end_rows]
            ),
            "end_to_end_max_wall_time_s": max(
                (row.wall_time_s for row in end_to_end_rows),
                default=0.0,
            ),
            "stress_modes": [asdict(row) for row in stress_rows],
        },
        "outputs": {name: str(path) for name, path in outputs.items()},
    }


def _mean(values: list[float] | list[int]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    rank = (len(sorted_values) - 1) * percentile_value / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = rank - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _planner_steering_reduction(rows: list[PlannerBenchmarkRow]) -> float:
    grid_effort = _mean([row.steering_effort_rad for row in rows if row.planner == "grid_astar"])
    hybrid_effort = _mean(
        [row.steering_effort_rad for row in rows if row.planner == "hybrid_astar"]
    )
    if grid_effort <= 0.0:
        return 0.0
    return (grid_effort - hybrid_effort) / grid_effort * 100.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce TerraScout demo artifacts and benchmarks."
    )
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip-gif", action="store_true", help="Skip animated GIF generation.")
    parser.add_argument(
        "--jobs", type=int, default=None, help="Parallel processes. Default: all processor cores."
    )
    args = parser.parse_args()

    summary = run_reproduce(
        artifacts_dir=args.artifacts_dir,
        seed=args.seed,
        generate_gif=not args.skip_gif,
        jobs=args.jobs,
    )
    benchmark_summary = summary["benchmark_summary"]
    print(
        "reproduced "
        f"success={benchmark_summary['mission_mean_success_rate']:.3f} "
        f"collisions={benchmark_summary['mission_total_collisions']} "
        f"artifacts={summary['artifacts_dir']}"
    )


if __name__ == "__main__":
    main()
