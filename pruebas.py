from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SEEDS = [0, 1, 2, 3, 4]


def run(cmd: list[str]) -> None:
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300)
    args = parser.parse_args()

    output_dir = Path("pruebas")
    output_dir.mkdir(exist_ok=True)

    base = [sys.executable, "entrenar.py", "--episodes", str(args.episodes)]

    for seed in SEEDS:
        run(base + ["--mode", "hybrid", "--seed", str(seed), "--output", f"pruebas/hibrido_seed{seed}.csv"])
        run(base + ["--mode", "baseline", "--seed", str(seed), "--output", f"pruebas/base_seed{seed}.csv"])

    for lr in [5e-4, 1e-3, 2e-3]:
        for seed in SEEDS:
            run(
                base
                + [
                    "--mode",
                    "hybrid",
                    "--learning-rate",
                    str(lr),
                    "--seed",
                    str(seed),
                    "--output",
                    f"pruebas/sweep_lr_{lr}_seed{seed}.csv",
                ]
            )

    for radius in [0.10, 0.16, 0.22]:
        for seed in SEEDS:
            run(
                base
                + [
                    "--mode",
                    "hybrid",
                    "--detector-radius",
                    str(radius),
                    "--seed",
                    str(seed),
                    "--output",
                    f"pruebas/sweep_radius_{radius}_seed{seed}.csv",
                ]
            )

    for max_self in [150, 400, 800]:
        for seed in SEEDS:
            run(
                base
                + [
                    "--mode",
                    "hybrid",
                    "--max-self-size",
                    str(max_self),
                    "--seed",
                    str(seed),
                    "--output",
                    f"pruebas/sweep_self_{max_self}_seed{seed}.csv",
                ]
            )

if __name__ == "__main__":
    main()
