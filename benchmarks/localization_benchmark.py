"""Run the TerraScout L2 particle-localization benchmark."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from terrascout.eval.benchmarks import (
    RELOCALIZATION_SUCCESS_M,
    LocalizationBenchmarkRow,
    percentile,
    run_localization_benchmark,
)


def run(output: Path = Path("artifacts/localization_benchmark.csv")) -> list[LocalizationBenchmarkRow]:
    return run_localization_benchmark(output)


def main() -> None:
    rows = run()
    errors = [row.final_pose_error_m for row in rows if row.layout == "small"]
    large_errors = [row.final_pose_error_m for row in rows if row.layout == "large"]
    recovered = sum(error <= RELOCALIZATION_SUCCESS_M for error in large_errors)
    print(
        f"max_prior_m={max(row.prior_position_error_m for row in rows):.2f} "
        f"max_prior_deg={max(row.prior_heading_error_deg for row in rows):.1f} "
        f"mean_error_m={sum(errors) / len(errors):.3f} "
        f"p95_error_m={percentile(errors, 95):.3f} "
        f"large_orchard_recovered={recovered}/{len(large_errors)} "
        f"max_particles={max(row.particle_count for row in rows)}"
    )


if __name__ == "__main__":
    main()
