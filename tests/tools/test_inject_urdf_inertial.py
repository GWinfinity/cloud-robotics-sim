"""Tests for tools/inject_urdf_inertial.py (Menagerie gold-tier fixups)."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.inject_urdf_inertial import (  # noqa: E402
    InertialError,
    inject_inertial,
    load_params,
    main,
)

_URDF = """<robot name="mini">
  <link name="base" />
  <link name="arm">
    <visual><geometry><box size="0.1 0.1 0.1" /></geometry></visual>
  </link>
  <link name="marker" />
  <joint name="j1" type="revolute">
    <parent link="base" /><child link="arm" />
    <limit effort="1" lower="-1" upper="1" velocity="1" />
  </joint>
  <joint name="j2" type="fixed">
    <parent link="arm" /><child link="marker" />
  </joint>
</robot>
"""

_PARAMS = {
    "version": 1,
    "links": {
        "arm": {
            "mass": 1.5,
            "origin": {"xyz": [0.01, 0.0, 0.02], "rpy": [0, 0, 0]},
            "inertia": {
                "ixx": 0.01,
                "ixy": 0.0,
                "ixz": 0.0,
                "iyy": 0.01,
                "iyz": 0.0,
                "izz": 0.01,
            },
        }
    },
}


def _write(tmp_path: Path) -> tuple[Path, Path]:
    """Write the synthetic mini robot URDF and its parameter file."""
    urdf_path = tmp_path / "mini.urdf"
    urdf_path.write_text(_URDF, encoding="utf-8")
    params_path = tmp_path / "params.yaml"
    params_path.write_text(yaml.safe_dump(_PARAMS), encoding="utf-8")
    return urdf_path, params_path


def test_inject_inserts_before_visual_and_is_idempotent(tmp_path: Path) -> None:
    """Injection honors schema order; a second run replaces, not duplicates."""
    urdf_path, params_path = _write(tmp_path)
    params = load_params(params_path)

    injected, replaced = inject_inertial(urdf_path, params)
    assert (injected, replaced) == (1, 0)

    tree = ET.parse(urdf_path)
    link = next(el for el in tree.getroot().iter("link") if el.get("name") == "arm")
    children = [child.tag for child in link]
    assert children.index("inertial") < children.index("visual")
    assert link.find("inertial").find("mass").get("value") == "1.5"
    # geometry-less marker link and fixed base stay untouched
    assert sum(1 for _ in tree.getroot().iter("inertial")) == 1

    again_injected, again_replaced = inject_inertial(urdf_path, params)
    assert (again_injected, again_replaced) == (0, 1)
    assert sum(1 for _ in ET.parse(urdf_path).getroot().iter("inertial")) == 1


def test_partial_coverage_refuses_to_write(tmp_path: Path) -> None:
    """Actuated links outside the params file abort the whole injection."""
    urdf_path, params_path = _write(tmp_path)
    params = load_params(params_path)
    params.pop("arm")
    with pytest.raises(InertialError, match="partial coverage"):
        inject_inertial(urdf_path, params)
    # file untouched
    assert "<inertial>" not in urdf_path.read_text(encoding="utf-8")


def test_unknown_param_link_aborts(tmp_path: Path) -> None:
    """Parameterising a link the URDF does not have aborts the injection."""
    urdf_path, params_path = _write(tmp_path)
    params = load_params(params_path)
    params["ghost"] = params.pop("arm")
    with pytest.raises(InertialError, match="absent from URDF"):
        inject_inertial(urdf_path, params)


def test_invalid_inertia_rejected_at_load(tmp_path: Path) -> None:
    """Non-positive-definite inertia tensors never reach the URDF."""
    bad = yaml.safe_load(yaml.safe_dump(_PARAMS))
    bad["links"]["arm"]["inertia"]["ixx"] = -1.0
    params_path = tmp_path / "bad.yaml"
    params_path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(InertialError, match="positive definite"):
        load_params(params_path)


def test_cli_end_to_end(tmp_path: Path) -> None:
    """CLI applies params and reports errors with exit code 2."""
    urdf_path, params_path = _write(tmp_path)
    rc = main(["--urdf", str(urdf_path), "--params", str(params_path)])
    assert rc == 0
    assert "<inertial>" in urdf_path.read_text(encoding="utf-8")
    assert (
        main(
            [
                "--urdf",
                str(tmp_path / "missing.urdf"),
                "--params",
                str(params_path),
            ]
        )
        == 2
    )
