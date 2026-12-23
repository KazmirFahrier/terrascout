"""Update or verify the README KPI snapshot from reproduce_summary.json."""

from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
SUMMARY = ROOT / "artifacts" / "reproduce_summary.json"
START = "<!-- TERRASCOUT_KPI_START -->"
END = "<!-- TERRASCOUT_KPI_END -->"


def build_kpi_block(summary_path: Path = SUMMARY) -> str:
    """Build the managed README KPI block."""

    summary = json.loads(summary_path.read_text())
    benchmark = summary["benchmark_summary"]
    mission = summary["mission"]
    return "\n".join([
        START,
        "Recorded simulation results. See the protocol and limitations below.",
        "",
        "| Experiment | Measured result |",
        "| --- | --- |",
        f"| Default mission ({mission.get('pose_source', 'unknown')}) | {_percent(mission['success_rate'])} requested goals serviced; {int(mission['collisions'])} contacts |",
        f"| Default suite, {_count(benchmark, 'mission_runs')} seeds | {_count(benchmark, 'mission_completed_runs')} runs serviced every goal; {_count(benchmark, 'mission_total_collisions')} ended in contact ({_count(benchmark, 'mission_tree_collisions')} with a tree); {_percent(benchmark.get('mission_mean_success_rate', 0.0))} mean requested goal completion; {benchmark.get('mission_median_completed_time_s', 0.0):.0f} s median time of a completed run |",
        f"| 30 row priority trials | {_count(benchmark, 'end_to_end_completed_runs')}/{_count(benchmark, 'end_to_end_runs')} runs completed all goals; {_count(benchmark, 'end_to_end_min_completed_goals')}/{_count(benchmark, 'end_to_end_priority_goals')} minimum completed goals; {_count(benchmark, 'end_to_end_total_collisions')} contacts across {_count(benchmark, 'end_to_end_runs')} runs |",
        f"| Moving mission localization, 30 rows | {benchmark['end_to_end_mean_pose_error_m']:.3f} m mean selected pose error |",
        f"| Static relocalization near the orchard edge, {_count(benchmark, 'localization_poses')} poses | {benchmark['localization_p95_pose_error_m']:.3f} m p95 final position error |",
        f"| Static relocalization in the middle of a large orchard | {_count(benchmark, 'localization_large_successes')}/{_count(benchmark, 'localization_large_poses')} poses within 0.25 m; largest error {benchmark.get('localization_large_max_error_m', 0.0):.1f} m |",
        f"| Constant velocity tracking, 100 scenes | {benchmark['tracking_mean_prediction_error_m']:.3f} m mean matched prediction error; {_percent(benchmark['tracking_mean_association_accuracy'])} ID continuity |",
        f"| Standalone EKF SLAM traversal, {_count(benchmark, 'slam_runs')} seeds | {benchmark.get('slam_mean_traversal_pose_error_m', 0.0):.2f} m mean pose error on the way, {benchmark['slam_mean_pose_error_m']:.2f} m at the end; {benchmark['slam_mean_landmark_error_m']:.2f} m mean map error; {benchmark.get('slam_mean_dead_reckoning_error_m', 0.0):.0f} m at the end without landmark updates |",
        f"| Planner comparison, {_count(benchmark, 'planner_cases')} routes | {_count(benchmark, 'planner_own_route_cases')} found by Hybrid A* itself, {_count(benchmark, 'planner_grid_fallback_cases')} by its grid fallback; {benchmark['planner_mean_steering_reduction_percent']:.1f}% heading change reduction where Hybrid A* found the route; {_budget_status(benchmark['planner_mean_wall_time_ms']['hybrid_astar'], 1000.0)} solve time (mean <=1 s) |",
        f"| Resource schedule versus exact oracle | {benchmark['resource_scheduler_max_optimality_gap_percent']:.3f}% maximum objective gap |",
        END,
    ])


def update_readme(readme_path: Path = README, summary_path: Path = SUMMARY) -> str:
    """Return README text with the managed KPI block replaced."""

    text = readme_path.read_text()
    block = build_kpi_block(summary_path)
    start = text.index(START)
    end = text.index(END) + len(END)
    return f"{text[:start]}{block}{text[end:]}"


def _count(benchmark: dict[str, float], key: str) -> int:
    return int(benchmark.get(key, 0))


def _percent(value: float) -> str:
    return f"{value * 100:.0f}%"


def _budget_status(value: float, budget: float) -> str:
    return "budget met" if value <= budget else "budget missed"


def main() -> None:
    parser = argparse.ArgumentParser(description="Update README KPI table from reproduce summary.")
    parser.add_argument("--readme", type=Path, default=README)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--check", action="store_true", help="Fail if README KPI block is stale.")
    args = parser.parse_args()

    updated = update_readme(args.readme, args.summary)
    current = args.readme.read_text()
    if args.check:
        reference = json.loads(args.summary.read_text())
        expected = reference.get("provenance", {}).get("source_sha256")
        if expected:
            fingerprint = hashlib.sha256()
            for source in sorted((ROOT / "terrascout").rglob("*.py")):
                fingerprint.update(str(source.relative_to(ROOT)).encode())
                fingerprint.update(source.read_bytes())
            if fingerprint.hexdigest() != expected:
                print("Reference evidence is from different Python source; reproduce and refresh it", file=sys.stderr)
                raise SystemExit(1)
        if updated != current:
            print("README KPI block is stale; run python docs/update_readme_kpis.py", file=sys.stderr)
            raise SystemExit(1)
        print("README KPI block is current")
        return
    args.readme.write_text(updated)
    print(args.readme)


if __name__ == "__main__":
    main()
