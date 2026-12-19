#!/usr/bin/env python3
"""Build-time and container-start import/backend smoke checks."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

_COMMON_MODULES = (
    "cloud_robotics_sim",
    "genesis",
    "coacd",
    "zstandard",
)


@dataclass(frozen=True)
class TargetSpec:
    """Expected Python, torch backend and module imports for an image target."""

    torch_backend: str
    expected_cuda_prefix: str | None
    extras: tuple[str, ...]
    required_modules: tuple[str, ...]


TARGET_SPECS: dict[str, TargetSpec] = {
    "worker-cpu": TargetSpec("cpu", None, ("k8s", "s3"), ("redis", "boto3")),
    "worker-gpu": TargetSpec("cu128", "12.8", ("k8s", "s3"), ("redis", "boto3")),
    "world-build": TargetSpec(
        "cpu",
        None,
        ("k8s", "s3", "fracture"),
        ("redis", "boto3", "manifold3d"),
    ),
    "world-fit": TargetSpec("cu128", "12.8", ("k8s", "s3"), ("redis", "boto3")),
    "edge": TargetSpec("cpu", None, ("deploy",), ("onnxruntime",)),
    "worker-musa": TargetSpec(
        "musa", None, ("k8s", "s3"), ("redis", "boto3", "torch_musa")
    ),
}


def check_environment(
    target: str,
    *,
    python_version: tuple[int, int],
    expected_python: tuple[int, int],
    torch_cuda: str | None,
    available_modules: dict[str, bool],
    package_file: str,
    source_root: str,
) -> list[str]:
    """Return human-readable errors for an image target environment."""
    spec = TARGET_SPECS.get(target)
    if spec is None:
        return [f"unknown build target {target!r}"]
    errors: list[str] = []
    if python_version != expected_python:
        errors.append(
            f"python {python_version[0]}.{python_version[1]} != expected "
            f"{expected_python[0]}.{expected_python[1]}"
        )
    if python_version < (3, 12) or python_version >= (3, 15):
        errors.append(f"python {python_version} outside >=3.12,<3.15")

    if spec.expected_cuda_prefix is None:
        if torch_cuda is not None:
            errors.append(f"expected CPU torch build, found CUDA {torch_cuda}")
    elif torch_cuda is None or not torch_cuda.startswith(spec.expected_cuda_prefix):
        errors.append(
            f"expected torch CUDA prefix {spec.expected_cuda_prefix}, got {torch_cuda}"
        )

    required = set(_COMMON_MODULES) | set(spec.required_modules)
    for module in sorted(required):
        if not available_modules.get(module, False):
            errors.append(f"module {module!r} is not importable")

    if not package_file:
        errors.append("cloud_robotics_sim has no importable file location")
    else:
        package_path = Path(package_file).resolve()
        try:
            package_path.relative_to(Path(source_root).resolve())
        except ValueError:
            pass
        else:
            errors.append(
                f"cloud_robotics_sim resolved from source tree {package_path} "
                "instead of installed environment"
            )
    return errors


def _load_target(default_file: Path) -> str:
    if default_file.is_file():
        return default_file.read_text(encoding="utf-8").strip()
    return "worker-cpu"


def main(argv: list[str] | None = None) -> int:
    """Run target import, backend and non-editable-install smoke checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default=None)
    parser.add_argument("--python-version", default="3.12")
    parser.add_argument("--source-root", default="/workspace/src")
    parser.add_argument("--target-file", type=Path, default=Path("/etc/crs-target"))
    args = parser.parse_args(argv)

    target = args.target or _load_target(args.target_file)
    parts = args.python_version.split(".")
    expected_python = (int(parts[0]), int(parts[1]))

    available: dict[str, bool] = {}
    required = set(_COMMON_MODULES)
    if target in TARGET_SPECS:
        required |= set(TARGET_SPECS[target].required_modules)
    for module in sorted(required):
        try:
            importlib.import_module(module)
            available[module] = True
        except Exception as exc:  # noqa: BLE001 - report all missing imports together
            print(f"module {module}: import failed: {type(exc).__name__}: {exc}")
            available[module] = False

    import torch

    spec_info = importlib.util.find_spec("cloud_robotics_sim")
    package_file = spec_info.origin if spec_info and spec_info.origin else ""
    errors = check_environment(
        target,
        python_version=(sys.version_info[0], sys.version_info[1]),
        expected_python=expected_python,
        torch_cuda=torch.version.cuda,
        available_modules=available,
        package_file=package_file,
        source_root=args.source_root,
    )
    if errors:
        for error in errors:
            print(f"smoke error: {error}", file=sys.stderr)
        return 1
    print(
        f"smoke ok: target={target} python={sys.version_info[:2]} "
        f"torch_cuda={torch.version.cuda} package={package_file}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
