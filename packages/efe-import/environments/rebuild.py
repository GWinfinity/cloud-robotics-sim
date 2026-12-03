"""Rebuild one optional probe venv from ``probe-venvs.yaml``."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="venv name from probe-venvs.yaml")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)
    data = yaml.safe_load((Path(__file__).with_name("probe-venvs.yaml")).read_text(encoding="utf-8"))
    record = next((item for item in data["venvs"] if item["name"] == args.name), None)
    if record is None:
        raise SystemExit(f"unknown probe venv: {args.name}")
    if record.get("name") == "consumer-venv":
        raise SystemExit("consumer-venv is managed by the repository's uv project")
    target = (args.repo_root / record["name"]).resolve()
    subprocess.run(["uv", "venv", "--python", record.get("python", "3.12"), str(target)], check=True)
    packages = record.get("packages") or []
    if packages:
        subprocess.run(["uv", "pip", "install", "--python", str(target / "Scripts/python.exe"), *packages], check=True)
    print(f"rebuilt {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
