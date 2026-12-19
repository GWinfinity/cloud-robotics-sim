"""Static and shell-level contracts for the PR-2 Docker build setup."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]

SPEC = importlib.util.spec_from_file_location(
    "docker_smoke_contract_module", ROOT / "tools" / "docker_smoke.py"
)
assert SPEC is not None and SPEC.loader is not None
smoke = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = smoke
SPEC.loader.exec_module(smoke)


def _run_instructions() -> list[str]:
    backslash = chr(92)
    lines = (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
    scripts: list[str] = []
    index = 0
    while index < len(lines):
        if lines[index].startswith("RUN "):
            buffer = lines[index][4:]
            while buffer.rstrip().endswith(backslash):
                buffer = buffer.rstrip()[:-1] + " "
                index += 1
                assert index < len(lines), "RUN continuation exceeds file"
                buffer += lines[index].strip()
            scripts.append(buffer)
        index += 1
    return scripts


def test_dockerfile_run_shell_scripts_parse_with_bash_n() -> None:
    """Every Dockerfile RUN block is syntactically valid bash."""
    scripts = _run_instructions()
    assert len(scripts) >= 3
    for script in scripts:
        result = subprocess.run(
            ["bash", "-n"], input=script, text=True, capture_output=True
        )
        assert result.returncode == 0, result.stderr


def test_dockerfile_pins_python_uv_and_backend_consistent_sync() -> None:
    """Python/uv versions, locked sync, explicit torch backend and checks agree."""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG BASE_IMAGE=ubuntu:24.04" in text
    assert "ARG PYTHON_VERSION=3.12" in text
    assert "ARG UV_VERSION=0.11.26" in text
    assert "PYTHON_VERSION=3.11" not in text
    assert "TAICHI_ARCH" not in text
    assert "install_torch.py" not in text
    assert "--frozen --no-dev" in text
    assert "--no-editable" in text
    assert "--no-install-package torch --no-install-package torchvision" in text
    assert "--torch-backend" in text
    assert "uv pip check" in text
    assert "tools/docker_smoke.py" in text
    for target in smoke.TARGET_SPECS:
        assert target in text


def test_target_specs_and_pure_environment_checks() -> None:
    """Target specs require the expected torch backend and modules, not extras."""
    expected = {
        "worker-cpu": ("cpu", None, ("k8s", "s3")),
        "worker-gpu": ("cu128", "12.8", ("k8s", "s3")),
        "world-build": ("cpu", None, ("k8s", "s3", "fracture")),
        "world-fit": ("cu128", "12.8", ("k8s", "s3")),
        "edge": ("cpu", None, ("deploy",)),
        "worker-musa": ("musa", None, ("k8s", "s3")),
    }
    for target, (backend, cuda_prefix, extras) in expected.items():
        spec = smoke.TARGET_SPECS[target]
        assert (spec.torch_backend, spec.expected_cuda_prefix, spec.extras) == (
            backend,
            cuda_prefix,
            extras,
        )
        modules = {
            "cloud_robotics_sim": True,
            "genesis": True,
            "coacd": True,
            "zstandard": True,
        }
        for module in spec.required_modules:
            modules[module] = True
        for required_module in spec.required_modules:
            assert required_module in modules
        errors = smoke.check_environment(
            target,
            python_version=(3, 12),
            expected_python=(3, 12),
            torch_cuda=cuda_prefix,
            available_modules=modules,
            package_file="/opt/venv/lib/python3.12/site-packages/cloud_robotics_sim/__init__.py",
            source_root="/workspace/src",
        )
        assert errors == [], (target, errors)

    errors = smoke.check_environment(
        "worker-cpu",
        python_version=(3, 11),
        expected_python=(3, 12),
        torch_cuda="12.8",
        available_modules={},
        package_file="/workspace/src/cloud_robotics_sim/__init__.py",
        source_root="/workspace/src",
    )
    assert len(errors) >= 5


def test_compose_development_targets_do_not_hide_venv() -> None:
    """Compose mounts source subdirectories, keeps container venv and drops Taichi."""
    for name, target, backend in (
        ("docker-compose.yml", "worker-cpu", "cpu"),
        ("docker-compose.gpu.yml", "worker-gpu", "cu128"),
    ):
        data = yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))
        (service,) = data["services"].values()
        args = service["build"]["args"]
        assert args["BUILD_TARGET"] == target
        assert args["TORCH_BACKEND"] == backend
        assert args["EDITABLE"] == "1"
        assert "dev,k8s" in args["EXTRAS"]
        assert "PYTHONPATH" in service["environment"]
        assert all("TAICHI" not in key for key in service["environment"])
        for volume in service["volumes"]:
            if isinstance(volume, str):
                assert not volume.startswith(".:")


def test_docker_entrypoint_default_and_explicit_backend(tmp_path: Path) -> None:
    """Entrypoint applies target default only when caller did not set backend."""
    shell = shutil.which("sh") or shutil.which("bash")
    assert shell is not None
    env_file = tmp_path / "genesis.env"
    env_file.write_text("export GENESIS_BACKEND=cuda\n", encoding="utf-8")
    script = str(ROOT / "tools" / "docker_entrypoint.sh")
    code = 'import os; print(os.environ["GENESIS_BACKEND"])'

    env: dict[str, Any] = dict(os.environ)
    env.pop("GENESIS_BACKEND", None)
    env["CRS_GENESIS_ENV_FILE"] = str(env_file)
    default_run = subprocess.run(
        [shell, script, "python", "-c", code],
        env=env,
        text=True,
        capture_output=True,
    )
    assert default_run.returncode == 0 and default_run.stdout.strip() == "cuda"

    env["GENESIS_BACKEND"] = "cpu"
    override_run = subprocess.run(
        [shell, script, "python", "-c", code],
        env=env,
        text=True,
        capture_output=True,
    )
    assert override_run.returncode == 0 and override_run.stdout.strip() == "cpu"
