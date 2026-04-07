#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


DEFAULT_SCENES = [
    "JFK",
    "LAX Terminal Loop",
    "Port Authority Bus Terminal",
    "Yankee",
]

CORGS_PLY_BOOTSTRAP = """
from pathlib import Path
import sys

from scene.colmap_loader import read_points3D_binary, read_points3D_text
from scene.dataset_readers import storePly

dataset = Path(sys.argv[1])
ply_path = dataset / "sparse" / "0" / "points3D.ply"
bin_path = dataset / "sparse" / "0" / "points3D.bin"
txt_path = dataset / "sparse" / "0" / "points3D.txt"

try:
    xyz, rgb, _ = read_points3D_binary(str(bin_path))
except Exception:
    xyz, rgb, _ = read_points3D_text(str(txt_path))

storePly(str(ply_path), xyz, rgb)
print(f"Wrote {ply_path}")
""".strip()


def repo_roots() -> dict[str, Path]:
    yang_root = Path(__file__).resolve().parents[2]
    return {
        "mipsplatting": yang_root / "Experiment_skyfall" / "mip-splatting",
        "corgs": yang_root / "Experiment_skyfall" / "CoR-GS",
    }


def env_python(env_name: str) -> Path:
    return Path.home() / "miniforge3" / "envs" / env_name / "bin" / "python"


def completed_result_path(method: str, output_dir: Path) -> Path:
    if method == "mipsplatting":
        return output_dir / "results.json"
    if method == "corgs":
        return output_dir / "results.json"
    raise ValueError(f"Unsupported method: {method}")


def build_commands(method: str, scene: str, gpu: int, port: int) -> tuple[Path, Path, Path, list[list[str]]]:
    roots = repo_roots()
    if method == "mipsplatting":
        repo = roots["mipsplatting"]
        python_bin = env_python("mipsplatting")
        dataset = repo / "data" / scene
        output_dir = repo / "output" / scene
        commands = [
            [
                str(python_bin),
                "train.py",
                "-s",
                str(dataset),
                "-m",
                str(output_dir),
                "--eval",
                "--kernel_size",
                "0.1",
                "--port",
                str(port),
            ],
            [
                str(python_bin),
                "render.py",
                "-m",
                str(output_dir),
                "--skip_train",
            ],
            [
                str(python_bin),
                "metrics.py",
                "-m",
                str(output_dir),
            ],
        ]
        return repo, dataset, output_dir, commands

    if method == "corgs":
        repo = roots["corgs"]
        python_bin = env_python("corgs")
        dataset = repo / "data" / "synthetic" / scene
        output_dir = repo / "output" / "synthetic" / scene
        commands = [
            [
                str(python_bin),
                "train.py",
                "--source_path",
                str(dataset),
                "-m",
                str(output_dir),
                "--eval",
                "-r",
                "4",
                "--n_views",
                "24",
                "--random_background",
                "--iterations",
                "30000",
                "--position_lr_max_steps",
                "30000",
                "--densify_until_iter",
                "15000",
                "--densify_grad_threshold",
                "0.0005",
                "--gaussiansN",
                "2",
                "--coprune",
                "--coprune_threshold",
                "20",
                "--coreg",
                "--sample_pseudo_interval",
                "1",
                "--start_sample_pseudo",
                "500",
                "--end_sample_pseudo",
                "30000",
                "--port",
                str(port),
            ],
            [
                str(python_bin),
                "render.py",
                "--source_path",
                str(dataset),
                "-m",
                str(output_dir),
                "--skip_train",
                "--render_depth",
            ],
            [
                str(python_bin),
                "metrics.py",
                "-s",
                str(dataset),
                "-m",
                str(output_dir),
            ],
        ]
        return repo, dataset, output_dir, commands

    raise ValueError(f"Unsupported method: {method}")


def format_command(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def run_command(
    cmd: list[str],
    cwd: Path,
    gpu: int,
    log_path: Path,
    dry_run: bool,
) -> None:
    print(f"$ CUDA_VISIBLE_DEVICES={gpu} {format_command(cmd)}")
    if dry_run:
        return

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.setdefault("OMP_NUM_THREADS", "4")

    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"\n$ CUDA_VISIBLE_DEVICES={gpu} {format_command(cmd)}\n")
        log_file.flush()
        process = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log_file.write(line)
        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, cmd)


def validate_dataset(dataset: Path) -> None:
    required = [
        dataset / "images",
        dataset / "sparse" / "0",
        dataset / "transforms_train.json",
        dataset / "transforms_test.json",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        missing_text = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Dataset is missing required files: {missing_text}")


def ensure_corgs_synthetic_ply(dataset: Path, repo: Path, gpu: int, log_path: Path, dry_run: bool) -> None:
    ply_path = dataset / "sparse" / "0" / "points3D.ply"
    if ply_path.exists():
        return

    print(f"Bootstrapping CoR-GS point cloud at {ply_path}")
    cmd = [
        str(env_python("corgs")),
        "-c",
        CORGS_PLY_BOOTSTRAP,
        str(dataset),
    ]
    run_command(cmd, cwd=repo, gpu=gpu, log_path=log_path, dry_run=dry_run)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run mip-splatting or CoR-GS on the new four scenes.")
    parser.add_argument("--method", choices=["mipsplatting", "corgs"], required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--port-base", type=int, default=None)
    parser.add_argument("--scene", dest="scenes", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    scenes = args.scenes or list(DEFAULT_SCENES)
    port_base = args.port_base
    if port_base is None:
        port_base = 6110 if args.method == "mipsplatting" else 6210

    for offset, scene in enumerate(scenes):
        repo, dataset, output_dir, commands = build_commands(
            args.method,
            scene,
            gpu=args.gpu,
            port=port_base + offset,
        )
        validate_dataset(dataset)
        output_dir.mkdir(parents=True, exist_ok=True)
        result_path = completed_result_path(args.method, output_dir)
        log_path = output_dir / f"run_{args.method}.log"

        print(f"\n=== {args.method} | {scene} ===")
        print(f"repo: {repo}")
        print(f"data: {dataset}")
        print(f"out : {output_dir}")
        print(f"log : {log_path}")

        if result_path.exists() and not args.force:
            print(f"Skipping {scene}, results already exist at {result_path}")
            continue

        if args.method == "corgs":
            ensure_corgs_synthetic_ply(
                dataset=dataset,
                repo=repo,
                gpu=args.gpu,
                log_path=log_path,
                dry_run=args.dry_run,
            )

        for cmd in commands:
            run_command(cmd, cwd=repo, gpu=args.gpu, log_path=log_path, dry_run=args.dry_run)

        if not args.dry_run and not result_path.exists():
            raise FileNotFoundError(f"Expected result file was not created: {result_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
