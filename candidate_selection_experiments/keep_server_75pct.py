"""Keep the SSH server filled with SSN candidate-selection runs.

This is a small server-side launcher for the hard
``s1_restoration_stress_maxloss`` case.  It keeps roughly 75% of the 96-core
server busy by launching new sidecar experiments whenever completed jobs free
CPU cores.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import time
from dataclasses import dataclass


RUNNER = pathlib.Path("candidate_selection_experiments/run_stress_candidate_selection.py")
OUTPUT_ROOT = pathlib.Path("candidate_selection_experiments/outputs")
PYTHON = pathlib.Path("/root/ssn_ssh_run/venv/bin/python")
PROCESS_TOKEN = "run_stress_candidate_selection.py"


@dataclass(frozen=True)
class JobSpec:
    tag: str
    scenario: str
    budget: int
    useful_ratio: float
    time_limit: int
    max_outer: int
    max_inner: int


def ratio_tag(value: float) -> str:
    return f"{int(round(value * 1000)):03d}"


def add_job(
    jobs: list[JobSpec],
    prefix: str,
    scenario: str,
    budget: int,
    useful_ratio: float,
    time_limit: int,
    max_outer: int,
    max_inner: int,
) -> None:
    jobs.append(
        JobSpec(
            tag=(
                f"{prefix}_{scenario}_b{budget}_u{ratio_tag(useful_ratio)}"
                f"_server_18d2faa_t{time_limit}_mo{max_outer}"
            ),
            scenario=scenario,
            budget=budget,
            useful_ratio=useful_ratio,
            time_limit=time_limit,
            max_outer=max_outer,
            max_inner=max_inner,
        )
    )


def build_queue() -> list[JobSpec]:
    """Prioritized queue: exploit the current b=2..7, u~=0.90 winner first."""

    jobs: list[JobSpec] = []

    # New stationarity-focused rescue experiments.  These follow the LLM
    # feedback: once R2 is tiny, trial-wise dual polish and active epigraph SQP
    # should attack the R1 plateau directly instead of broadening P candidates.
    rescue_ratios = [0.880, 0.900, 0.915, 0.920, 0.940]
    for scenario in ["stationarity_rescue_b4_useful090", "stationarity_rescue_b6_useful090"]:
        for budget in [2, 3, 4, 5, 6, 8]:
            for useful_ratio in rescue_ratios:
                add_job(
                    jobs,
                    "autofill_sqp",
                    scenario,
                    budget,
                    useful_ratio,
                    time_limit=14400,
                    max_outer=30000,
                    max_inner=50000,
                )

    for budget in [2, 3, 4, 5, 6, 8]:
        for useful_ratio in rescue_ratios:
            add_job(
                jobs,
                "autofill_trialpolish",
                "trial_polish_b4_useful090",
                budget,
                useful_ratio,
                time_limit=10800,
                max_outer=24000,
                max_inner=40000,
            )

    # First priority: longer continuations near the current best plateau.
    fine_ratios = [0.880, 0.885, 0.890, 0.895, 0.900, 0.905, 0.910, 0.915, 0.920]
    for budget in [2, 3, 4, 5, 6, 7, 8, 10]:
        for useful_ratio in fine_ratios:
            add_job(
                jobs,
                "autofill_fine",
                "best_pool16_useful090",
                budget,
                useful_ratio,
                time_limit=14400,
                max_outer=30000,
                max_inner=50000,
            )

    # Second priority: test whether stricter acceptance can push below R1~=4.65e-3.
    strict_ratios = [0.925, 0.930, 0.940, 0.950, 0.970, 0.990]
    for budget in [1, 2, 3, 4, 5, 6, 8, 12]:
        for useful_ratio in strict_ratios:
            add_job(
                jobs,
                "autofill_strict",
                "best_pool16_useful090",
                budget,
                useful_ratio,
                time_limit=14400,
                max_outer=30000,
                max_inner=50000,
            )

    # Third priority: broader map, in case the best basin was missed.
    broad_ratios = [0.750, 0.800, 0.825, 0.850, 0.875, 0.900, 0.925, 0.950, 0.975]
    for budget in [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32]:
        for useful_ratio in broad_ratios:
            add_job(
                jobs,
                "autofill_broad",
                "best_pool16_useful090",
                budget,
                useful_ratio,
                time_limit=10800,
                max_outer=24000,
                max_inner=40000,
            )

    # Last priority: a smaller dual-correction pass.  It has not led so far,
    # but keeping a few tests is cheap while the queue backfills idle cores.
    for budget in [2, 4, 6, 8, 12, 16]:
        for useful_ratio in [0.880, 0.900, 0.920, 0.950]:
            add_job(
                jobs,
                "autofill_dual",
                "best_pool16_dual_useful090",
                budget,
                useful_ratio,
                time_limit=10800,
                max_outer=24000,
                max_inner=40000,
            )

    return jobs


def running_count() -> int:
    proc = subprocess.run(
        "ps -eo args= | grep '[r]un_stress_candidate_selection.py' | wc -l",
        shell=True,
        text=True,
        check=False,
        capture_output=True,
    )
    try:
        return int(proc.stdout.strip())
    except ValueError:
        return 0


def output_exists(job: JobSpec) -> bool:
    out = OUTPUT_ROOT / job.tag
    return (out / "heartbeat.json").exists() or (out / "results/summary/summary.csv").exists()


def launch(job: JobSpec) -> int:
    out = OUTPUT_ROOT / job.tag
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    cmd = [
        str(PYTHON),
        "-B",
        str(RUNNER),
        "--scenario",
        job.scenario,
        "--time-limit",
        str(job.time_limit),
        "--max-outer",
        str(job.max_outer),
        "--max-inner",
        str(job.max_inner),
        "--flush-every",
        "25",
        "--candidate-budget",
        str(job.budget),
        "--ssn-useful-ratio",
        str(job.useful_ratio),
        "--output-tag",
        job.tag,
    ]
    log = open(out / "nohup.log", "ab", buffering=0)
    proc = subprocess.Popen(
        cmd,
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        env=env,
    )
    return proc.pid


def fill_once(target: int, batch_delay: float) -> int:
    queue = build_queue()
    launched = 0
    live = running_count()
    for job in queue:
        if live >= target:
            break
        if output_exists(job):
            continue
        pid = launch(job)
        launched += 1
        live += 1
        print(f"LAUNCHED pid={pid} tag={job.tag}", flush=True)
        time.sleep(batch_delay)
    print(f"STATUS running={running_count()} launched={launched} target={target}", flush=True)
    return launched


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=72)
    parser.add_argument("--interval-sec", type=int, default=180)
    parser.add_argument("--batch-delay-sec", type=float, default=0.15)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    if not RUNNER.exists():
        raise SystemExit(f"runner not found: {RUNNER}")
    if not PYTHON.exists():
        raise SystemExit(f"python not found: {PYTHON}")

    while True:
        fill_once(args.target, args.batch_delay_sec)
        if args.once:
            break
        time.sleep(args.interval_sec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
