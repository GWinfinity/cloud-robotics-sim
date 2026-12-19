"""Tests for ``scripts/smoke_imported_objects.py`` with a faked Genesis.

The script needs a GPU only for the simulation. Everything around it, which
instances are discovered, which are reported, and what the exit code is, is
checked here with a ``genesis`` stand-in whose objects rest where the test
puts them.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cloud_robotics_sim.robotwin.object_library import (  # noqa: E402
    RoboTwinObjectLibrary,
)
from scripts import smoke_imported_objects as smoke  # noqa: E402
from scripts.expand_object_library import parse_smoke_output  # noqa: E402


def _make_glb_class(root: Path, name: str, count: int, *, missing: int = -1) -> Path:
    """Write ``count`` GLB instances; ``missing`` names one without its mesh."""
    class_dir = root / name
    (class_dir / "collision").mkdir(parents=True)
    for index in range(count):
        (class_dir / f"model_data{index}.json").write_text(
            json.dumps(
                {"center": [0, 0, 0], "extents": [0.05, 0.05, 0.05], "scale": [1, 1, 1]}
            ),
            encoding="utf-8",
        )
        if index != missing:
            (class_dir / "collision" / f"base{index}.glb").write_bytes(b"glb")
    return class_dir


def _make_urdf_class(
    root: Path, name: str, subdirs: tuple[str, ...], bbox_height: float | None = None
) -> None:
    """Write a PartNet-Mobility class with a URDF per numeric sub-directory."""
    for sub in subdirs:
        instance_dir = root / name / sub
        instance_dir.mkdir(parents=True)
        (instance_dir / "mobility.urdf").write_text(
            "<robot name='x'/>", encoding="utf-8"
        )
        (instance_dir / "model_data.json").write_text(
            json.dumps({"scale": [1.0, 1.0, 1.0]}), encoding="utf-8"
        )
        if bbox_height is not None:
            (instance_dir / "bounding_box.json").write_text(
                json.dumps({"min": [0, 0, 0], "max": [0.5, 0.5, bbox_height]}),
                encoding="utf-8",
            )


def _instance_of(file: str) -> int:
    """Read the instance index back out of an asset path."""
    path = Path(file)
    if path.name == "mobility.urdf":
        return int(path.parent.name)
    match = re.search(r"base(\d+)\.glb$", path.name)
    assert match is not None
    return int(match.group(1))


@pytest.fixture()
def fake_genesis() -> SimpleNamespace:
    """Patch ``genesis``: every spawned object rests at ``heights[index]`` when
    it is free, and its base moves by ``drift[index]`` when it is pinned.
    """
    state = SimpleNamespace(
        heights={},
        drift={},
        qpos={},
        inits=[],
        builds=0,
        steps=0,
        spawns=[],
        pinned={},
        poses={},
    )

    class Plane:
        pass

    class Morph:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class Entity:
        def __init__(self, index: int, pos: tuple[float, float, float]) -> None:
            self.index = index
            self.pos = pos

        def get_qpos(self) -> np.ndarray:
            if self.index in state.qpos:
                return np.asarray(state.qpos[self.index], dtype=np.float64)
            z = state.heights.get(self.index, 0.05)
            return np.array([0.0, 0.0, z, 1.0, 0.0, 0.0, 0.0])

        def get_pos(self) -> np.ndarray:
            moved = np.asarray(self.pos, dtype=np.float64) + np.asarray(
                state.drift.get(self.index, (0.0, 0.0, 0.0)), dtype=np.float64
            )
            return moved

    class Scene:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def add_entity(self, morph: Any, **kwargs: Any) -> Any:
            if isinstance(morph, Plane):
                return "plane"
            index = _instance_of(morph.kwargs["file"])
            state.spawns.append(index)
            state.pinned[index] = morph.kwargs["fixed"]
            state.poses[index] = morph.kwargs["pos"]
            return Entity(index, morph.kwargs["pos"])

        def build(self) -> None:
            state.builds += 1

        def step(self) -> None:
            state.steps += 1

    fake = SimpleNamespace(
        init=lambda **kwargs: state.inits.append(kwargs),
        gpu="gpu-backend",
        Scene=Scene,
        morphs=SimpleNamespace(Plane=Plane, Mesh=Morph, URDF=Morph),
        surfaces=SimpleNamespace(Default=lambda **kwargs: kwargs),
        state=state,
    )
    with mock.patch.dict(sys.modules, {"genesis": fake, "trimesh": None}):
        yield fake


def _run(
    capsys: pytest.CaptureFixture[str],
    objects_dir: Path,
    class_name: str,
    *extra: str,
) -> tuple[int, str]:
    code = smoke.main(
        [
            "--objects-dir",
            str(objects_dir),
            "--class-name",
            class_name,
            "--steps",
            "5",
            *extra,
        ]
    )
    return code, capsys.readouterr().out


def _parsed(text: str) -> dict[int, dict[str, float | bool]]:
    """The parsed results with an unmeasured reading left out."""
    return {
        index: {key: value for key, value in result.items() if value == value}
        for index, result in parse_smoke_output(text).items()
    }


def test_every_glb_instance_is_tested(
    tmp_path: Path, fake_genesis: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """A healthy GLB class reports one line per instance and exits 0."""
    _make_glb_class(tmp_path, "001_bottle-gen", 2)

    code, out = _run(capsys, tmp_path, "001_bottle-gen")

    assert code == 0
    assert "instances [0, 1]" in out
    assert "instance 0:" in out and "instance 1:" in out
    assert out.rstrip().endswith("SUCCESS")
    assert fake_genesis.state.spawns == [0, 1]
    assert fake_genesis.state.pinned == {0: False, 1: False}
    assert fake_genesis.state.steps == 5
    assert _parsed(out) == {
        0: {"z": 0.05, "limit": 0.2, "finite": True, "ok": True},
        1: {"z": 0.05, "limit": 0.2, "finite": True, "ok": True},
    }


def test_urdf_instances_are_pinned_and_stay_put(
    tmp_path: Path, fake_genesis: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """A PartNet-Mobility class used to yield zero tested instances and SUCCESS.

    Cabinets and appliances are used with a fixed base, so that is how the
    smoke spawns them: the base must be where it was put and the state finite.
    """
    _make_urdf_class(tmp_path, "009_kettle", ("102730", "102738"))

    code, out = _run(capsys, tmp_path, "009_kettle")

    assert code == 0
    assert "instances [102730, 102738]" in out
    assert fake_genesis.state.spawns == [102730, 102738]
    assert fake_genesis.state.pinned == {102730: True, 102738: True}
    assert fake_genesis.state.poses[102730] == (-0.15, 0.0, 0.25)
    assert (
        "instance 102730: fixed base drift=0.0000 (limit 0.0050) finite=True -> OK"
        in out
    )
    assert _parsed(out) == {
        102730: {"drift": 0.0, "limit": 0.005, "finite": True, "ok": True},
        102738: {"drift": 0.0, "limit": 0.005, "finite": True, "ok": True},
    }


def test_a_pinned_base_that_moves_fails_the_class(
    tmp_path: Path, fake_genesis: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fixed base has no reason to move; one that does fails its instance."""
    _make_urdf_class(tmp_path, "009_kettle", ("102730", "102738"))
    fake_genesis.state.drift = {102738: (0.0, 0.0, 0.02)}

    code, out = _run(capsys, tmp_path, "009_kettle")

    assert code == 1
    assert (
        "instance 102738: fixed base drift=0.0200 (limit 0.0050) finite=True -> FAIL"
        in out
    )
    assert (
        "instance 102730: fixed base drift=0.0000 (limit 0.0050) finite=True -> OK"
        in out
    )
    assert out.rstrip().endswith("FAILURE")


def test_a_pinned_base_with_a_non_finite_state_fails(
    tmp_path: Path, fake_genesis: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """A joint that blew up is caught even though the base itself did not move."""
    _make_urdf_class(tmp_path, "009_kettle", ("102730",))
    fake_genesis.state.qpos = {102730: [0.0, 0.0, 0.25, 1.0, 0.0, 0.0, float("nan")]}

    code, out = _run(capsys, tmp_path, "009_kettle")

    assert code == 1
    assert (
        "instance 102730: fixed base drift=0.0000 (limit 0.0050) finite=False -> FAIL"
        in out
    )


def test_urdf_free_base_checks_the_resting_height(
    tmp_path: Path, fake_genesis: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """With ``--urdf-free-base`` a URDF instance is spawned free and checked by height."""
    _make_urdf_class(tmp_path, "009_kettle", ("102730", "102738"))
    fake_genesis.state.heights = {102730: 0.1, 102738: 0.9}

    code, out = _run(capsys, tmp_path, "009_kettle", "--urdf-free-base")

    assert code == 0
    assert fake_genesis.state.pinned == {102730: False, 102738: False}
    assert "instance 102738: z=0.9000 (limit 2.5000) finite=True -> OK" in out
    assert _parsed(out) == {
        102730: {"z": 0.1, "limit": 2.5, "finite": True, "ok": True},
        102738: {"z": 0.9, "limit": 2.5, "finite": True, "ok": True},
    }


def test_urdf_instance_flung_out_fails_the_class(
    tmp_path: Path, fake_genesis: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """One free instance that did not settle makes the whole class fail."""
    _make_urdf_class(tmp_path, "009_kettle", ("102730", "102738"))
    fake_genesis.state.heights = {102730: 0.1, 102738: 7.0}

    code, out = _run(capsys, tmp_path, "009_kettle", "--urdf-free-base")

    assert code == 1
    assert "instance 102738: z=7.0000 (limit 2.5000) finite=True -> FAIL" in out
    assert "instance 102730: z=0.1000 (limit 2.5000) finite=True -> OK" in out
    assert out.rstrip().endswith("FAILURE")


def test_empty_class_is_a_failure(
    tmp_path: Path, fake_genesis: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """A class with no loadable instance must not pass over zero tests."""
    (tmp_path / "001_empty").mkdir()

    code, out = _run(capsys, tmp_path, "001_empty")

    assert code == 1
    assert "FAILURE: class 001_empty: no loadable instance found" in out
    assert "SUCCESS" not in out
    assert fake_genesis.state.spawns == []


def test_missing_class_is_a_failure(
    tmp_path: Path, fake_genesis: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unknown class name is reported and exits non-zero."""
    (tmp_path / "001_other").mkdir()

    code, out = _run(capsys, tmp_path, "999_missing")

    assert code == 1
    assert "FAILURE" in out and "class dir not found" in out
    assert "SUCCESS" not in out


def test_unspawnable_instance_fails_the_class(
    tmp_path: Path, fake_genesis: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """An instance whose mesh is missing is reported, not dropped from the test."""
    _make_glb_class(tmp_path, "001_bottle-gen", 2, missing=1)

    code, out = _run(capsys, tmp_path, "001_bottle-gen")

    assert code == 1
    assert "instance 0: z=0.0500 (limit 0.2000) finite=True -> OK" in out
    assert (
        "instance 1: z=nan (limit nan) finite=False -> FAIL (FileNotFoundError" in out
    )
    assert "tested 2 instances, spawned 1" in out
    assert out.rstrip().endswith("FAILURE")


def test_fewer_results_than_instances_is_a_failure(
    tmp_path: Path, fake_genesis: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run is only trusted when every discovered instance has a result."""
    _make_glb_class(tmp_path, "001_bottle-gen", 2)
    short = ([], 0)

    code, out = _run_with_results(capsys, tmp_path, short)

    assert code == 1
    assert "FAILURE: got 0 results for 2 instances" in out


def _run_with_results(
    capsys: pytest.CaptureFixture[str], objects_dir: Path, results: Any
) -> tuple[int, str]:
    with mock.patch.object(smoke, "run_smoke", return_value=results):
        return _run(capsys, objects_dir, "001_bottle-gen")


def test_discover_instances_lists_both_layouts(tmp_path: Path) -> None:
    """Discovery uses the all-layout enumeration, not the GLB-only one."""
    _make_glb_class(tmp_path, "001_bottle-gen", 1)
    _make_urdf_class(tmp_path, "009_kettle", ("102730",))
    lib = RoboTwinObjectLibrary(tmp_path)

    assert smoke.discover_instances(lib, "001_bottle-gen") == [0]
    assert smoke.discover_instances(lib, "009_kettle") == [102730]
    (tmp_path / "002_none").mkdir()
    with pytest.raises(smoke.SmokeError, match="no loadable instance"):
        smoke.discover_instances(lib, "002_none")


def test_height_limit_follows_the_instance(tmp_path: Path) -> None:
    """The admitted height comes from the metadata that each layout carries."""
    _make_glb_class(tmp_path, "001_toy", 1)
    _make_urdf_class(tmp_path, "009_kettle", ("102730",), bbox_height=1.2)
    _make_urdf_class(tmp_path, "010_plain", ("5",))
    (tmp_path / "001_toy" / "model_data0.json").unlink()
    (tmp_path / "001_toy" / "model_data0.json").write_text(
        json.dumps(
            {"extents": [0.4, 1.3, 0.4], "scale": [1, 1, 1], "keep_scale": True}
        ),
        encoding="utf-8",
    )
    lib = RoboTwinObjectLibrary(tmp_path)

    assert smoke.height_limit(lib.get_instance("001_toy")) == pytest.approx(1.3)
    assert smoke.height_limit(lib.get_instance("009_kettle")) == pytest.approx(1.2)
    assert (
        smoke.height_limit(lib.get_instance("010_plain")) == smoke.URDF_FALLBACK_HEIGHT
    )


def test_settle_check_rejects_sunk_flung_and_non_finite(
    tmp_path: Path, fake_genesis: SimpleNamespace
) -> None:
    """Only a finite height inside the admitted range passes."""
    _make_glb_class(tmp_path, "001_toy", 1)
    inst = RoboTwinObjectLibrary(tmp_path).get_instance("001_toy")

    def at(z: float) -> smoke.SettleResult:
        return smoke.settle_check(inst, np.array([0.0, 0.0, z, 1.0, 0.0, 0.0, 0.0]))

    assert at(0.05).ok
    assert not at(-0.06).ok
    assert not at(0.21).ok
    assert not at(float("nan")).ok
    assert not at(float("inf")).ok
    # a batched scene reports (n_qs, n_envs); the first environment is read
    batched = smoke.settle_check(inst, np.array([[0.0], [0.0], [0.05], [1.0]]))
    assert batched.z == pytest.approx(0.05) and batched.ok


def test_settle_check_for_a_fixed_base(tmp_path: Path) -> None:
    """A pinned base is judged by how far it moved, not by its resting height."""
    _make_urdf_class(tmp_path, "009_kettle", ("102730",))
    inst = RoboTwinObjectLibrary(tmp_path).get_instance("009_kettle")
    state = np.array([0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0])
    spawn = (0.0, 0.0, 0.25)

    def base_at(x: float, qpos: np.ndarray = state) -> smoke.SettleResult:
        return smoke.settle_check(
            inst, qpos, base_pos=np.array([x, 0.0, 0.25]), spawn_pos=spawn
        )

    stayed = base_at(0.0)
    assert (
        stayed.ok
        and stayed.drift == 0.0
        and stayed.z_limit == smoke.BASE_DRIFT_TOLERANCE
    )
    assert base_at(0.004).ok
    moved = base_at(0.02)
    assert not moved.ok and moved.drift == pytest.approx(0.02)
    assert not base_at(0.0, np.array([0.0, 0.0, 0.25, 1.0, 0.0, 0.0, np.nan])).ok
    assert not base_at(float("nan")).ok
    # with no spawn position to compare against, the instance is checked by height
    height = smoke.settle_check(inst, state, base_pos=np.array([0.0, 0.0, 0.25]))
    assert height.ok and math.isnan(height.drift)
