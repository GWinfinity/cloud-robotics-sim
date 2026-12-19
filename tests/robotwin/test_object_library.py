"""Unit tests for ``cloud_robotics_sim.robotwin.object_library`` (no GPU needed)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from cloud_robotics_sim.robotwin.object_library import (
    ObjectInstance,
    RoboTwinObjectLibrary,
    normalize_scale,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_OBJECTS_DIR = REPO_ROOT / "assets" / "robotwin" / "objects" / "objects"


def _make_class(root: Path, name: str, n_instances: int, with_glb: bool = True) -> Path:
    class_dir = root / name
    (class_dir / "collision").mkdir(parents=True)
    for i in range(n_instances):
        (class_dir / f"model_data{i}.json").write_text(
            json.dumps(
                {
                    "center": [0.0, 0.1 * i, 0.0],
                    "extents": [0.1, 0.2, 0.3],
                    "scale": [0.5, 0.5, 0.5],
                }
            ),
            encoding="utf-8",
        )
        if with_glb:
            (class_dir / "collision" / f"base{i}.glb").write_bytes(b"glb")
    return class_dir


@pytest.fixture()
def fake_library(tmp_path: Path) -> RoboTwinObjectLibrary:
    """Build a fake two-class object library in a temp dir."""
    _make_class(tmp_path, "002_bowl", 2)
    _make_class(tmp_path, "001_bottle", 3)
    (tmp_path / "readme.txt").write_text("not a class", encoding="utf-8")
    (tmp_path / "objaverse").mkdir()  # not matching NNN_ pattern
    return RoboTwinObjectLibrary(tmp_path)


def test_list_classes_sorted_and_filtered(fake_library: RoboTwinObjectLibrary) -> None:
    """Class listing is sorted and non-class dirs are skipped."""
    assert fake_library.list_classes() == ["001_bottle", "002_bowl"]


def test_instance_count(fake_library: RoboTwinObjectLibrary) -> None:
    """Instance count matches the number of model_data files."""
    assert fake_library.instance_count("001_bottle") == 3
    assert fake_library.instance_count("002_bowl") == 2


def test_get_instance_fields(fake_library: RoboTwinObjectLibrary) -> None:
    """Instance fields are parsed from model_data + glb path."""
    inst = fake_library.get_instance("001_bottle", 1)
    assert isinstance(inst, ObjectInstance)
    assert inst.class_name == "001_bottle"
    assert inst.index == 1
    assert inst.asset_path.name == "base1.glb"
    assert inst.scale == (0.5, 0.5, 0.5)
    assert inst.extents == (0.1, 0.2, 0.3)
    assert inst.kind == "glb"
    assert inst.scaled_extents == pytest.approx((0.05, 0.1, 0.15))


def test_get_instance_errors(fake_library: RoboTwinObjectLibrary) -> None:
    """Missing class and bad index raise errors."""
    with pytest.raises(FileNotFoundError):
        fake_library.get_instance("999_missing")
    with pytest.raises(IndexError):
        fake_library.get_instance("001_bottle", 99)


def test_first_instance_nonzero_start(tmp_path: Path) -> None:
    """Some classes start numbering at 1 (like the real 002_bowl)."""
    class_dir = tmp_path / "002_bowl"
    (class_dir / "collision").mkdir(parents=True)
    for i in (1, 2):
        (class_dir / f"model_data{i}.json").write_text(
            json.dumps({"center": [0, 0, 0], "extents": [1, 1, 1], "scale": [1, 1, 1]}),
            encoding="utf-8",
        )
        (class_dir / "collision" / f"base{i}.glb").write_bytes(b"glb")
    lib = RoboTwinObjectLibrary(tmp_path)
    assert lib.instance_indices("002_bowl") == [1, 2]
    inst = lib.get_instance("002_bowl")
    assert inst.index == 1
    assert inst.asset_path.name == "base1.glb"


def test_urdf_class(tmp_path: Path) -> None:
    """PartNet-Mobility layout: numbered subdirs with mobility.urdf."""
    class_dir = tmp_path / "009_kettle"
    for sub in ("102730", "102738"):
        d = class_dir / sub
        d.mkdir(parents=True)
        (d / "mobility.urdf").write_text("<robot name='x'/>", encoding="utf-8")
    (class_dir / "102730" / "model_data.json").write_text(
        json.dumps({"scale": [0.2]}), encoding="utf-8"
    )
    lib = RoboTwinObjectLibrary(tmp_path)
    assert lib.class_kind("009_kettle") == "urdf"
    inst = lib.get_instance("009_kettle")
    assert inst.kind == "urdf"
    assert inst.asset_path.name == "mobility.urdf"
    assert "102730" in str(inst.asset_path)
    assert inst.scale == (0.2, 0.2, 0.2)


def test_missing_glb(tmp_path: Path) -> None:
    """Missing collision mesh raises FileNotFoundError."""
    _make_class(tmp_path, "003_plate", 1, with_glb=False)
    lib = RoboTwinObjectLibrary(tmp_path)
    with pytest.raises(FileNotFoundError):
        lib.get_instance("003_plate", 0)


def test_missing_dir(tmp_path: Path) -> None:
    """Missing objects dir raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        RoboTwinObjectLibrary(tmp_path / "nope")


def test_normalize_scale() -> None:
    """Oversized meshes are shrunk, normal ones unchanged."""
    # normal object: unchanged
    assert normalize_scale(1.9, (0.132, 0.132, 0.132)) == (0.132, 0.132, 0.132)
    # missing metadata: 1.93 m raw mesh shrunk to 0.20 m target height
    out = normalize_scale(1.928, (1.0, 1.0, 1.0))
    assert out[1] * 1.928 == pytest.approx(0.20)
    assert out[0] == out[1] == out[2]
    # degenerate raw height: unchanged
    assert normalize_scale(0.0, (1.0, 1.0, 1.0)) == (1.0, 1.0, 1.0)


# ---------------------------------------------------------------------------
# URDF layout: an instance index is its numeric directory name
# ---------------------------------------------------------------------------


def _make_urdf_class(
    root: Path,
    name: str,
    subdirs: tuple[str, ...],
    metadata: dict[str, Any] | None = None,
    bbox: dict[str, list[float]] | None = None,
) -> Path:
    """Write a PartNet-Mobility class with one ``mobility.urdf`` per sub-dir."""
    class_dir = root / name
    for sub in subdirs:
        instance_dir = class_dir / sub
        instance_dir.mkdir(parents=True)
        (instance_dir / "mobility.urdf").write_text(
            "<robot name='x'/>", encoding="utf-8"
        )
        if metadata is not None:
            (instance_dir / "model_data.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
        if bbox is not None:
            (instance_dir / "bounding_box.json").write_text(
                json.dumps(bbox), encoding="utf-8"
            )
    return class_dir


def test_urdf_instance_indices_are_directory_names(tmp_path: Path) -> None:
    """URDF instances are addressed by their numeric directory, not by position."""
    _make_urdf_class(tmp_path, "009_kettle", ("102730", "102738"))
    lib = RoboTwinObjectLibrary(tmp_path)
    # the old accessor keeps its meaning for the existing GLB callers
    assert lib.instance_indices("009_kettle") == []
    assert lib.urdf_instance_indices("009_kettle") == [102730, 102738]
    assert lib.available_instance_indices("009_kettle") == [102730, 102738]
    assert lib.instance_count("009_kettle") == 2
    assert lib.class_kind("009_kettle") == "urdf"

    first = lib.get_instance("009_kettle")
    assert first.index == 102730
    second = lib.get_instance("009_kettle", 102738)
    assert second.index == 102738
    assert second.asset_path.parent.name == "102738"
    assert second.kind == "urdf"
    # "the second sub-directory" is not an instance of this class
    with pytest.raises(IndexError, match="urdf instance 1 not available"):
        lib.get_instance("009_kettle", 1)
    with pytest.raises(IndexError, match="have \\[102730, 102738\\]"):
        lib.get_instance("009_kettle", 102731)


def test_available_instance_indices_keeps_the_glb_contract(tmp_path: Path) -> None:
    """GLB classes enumerate as before and win over a stray URDF sub-directory."""
    _make_class(tmp_path, "001_bottle", 3)
    lib = RoboTwinObjectLibrary(tmp_path)
    assert lib.available_instance_indices("001_bottle") == [0, 1, 2]
    assert lib.instance_count("001_bottle") == 3
    _make_urdf_class(tmp_path, "001_bottle", ("777",))
    assert lib.available_instance_indices("001_bottle") == [0, 1, 2]
    assert lib.class_kind("001_bottle") == "glb"
    assert lib.get_instance("001_bottle", 2).kind == "glb"


def test_non_numeric_urdf_dir_is_reported_and_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A non-numeric instance directory has no index: skipped, but not silently."""
    _make_urdf_class(tmp_path, "009_kettle", ("102730", "kettle_b"))
    _make_urdf_class(tmp_path, "010_named", ("alpha",))
    lib = RoboTwinObjectLibrary(tmp_path)
    logger_name = "cloud_robotics_sim.robotwin.object_library"
    with caplog.at_level(logging.WARNING, logger=logger_name):
        assert lib.available_instance_indices("009_kettle") == [102730]
    assert "kettle_b" in caplog.text

    assert lib.available_instance_indices("010_named") == []
    assert lib.instance_count("010_named") == 0
    with pytest.raises(FileNotFoundError, match="neither model_data"):
        lib.class_kind("010_named")
    with pytest.raises(FileNotFoundError, match="no mobility.urdf"):
        lib.get_instance("010_named")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, (1.0, 1.0, 1.0)),
        (0.2, (0.2, 0.2, 0.2)),
        ([0.2], (0.2, 0.2, 0.2)),
        ([0.2, 0.2, 0.2], (0.2, 0.2, 0.2)),
        ([0.2, 0.4, 0.2], (0.2, 0.4, 0.2)),
    ],
)
def test_urdf_scale_metadata(
    tmp_path: Path, raw: Any, expected: tuple[float, float, float]
) -> None:
    """A metadata scale of one number or three is read as three numbers."""
    metadata = {} if raw is None else {"scale": raw}
    _make_urdf_class(tmp_path, "009_kettle", ("102730",), metadata)
    inst = RoboTwinObjectLibrary(tmp_path).get_instance("009_kettle")
    assert inst.scale == expected


@pytest.mark.parametrize(
    "raw", [[0.2, 0.4], "abc", [0.2, -1.0, 0.2], [1, 2, "x"], True]
)
def test_urdf_scale_metadata_must_be_usable(tmp_path: Path, raw: Any) -> None:
    """A scale that is not one or three finite positive numbers is rejected."""
    _make_urdf_class(tmp_path, "009_kettle", ("102730",), {"scale": raw})
    with pytest.raises(ValueError, match="scale"):
        RoboTwinObjectLibrary(tmp_path).get_instance("009_kettle")


# ---------------------------------------------------------------------------
# spawn_in_scene: what reaches gs.morphs
# ---------------------------------------------------------------------------


def _fake_genesis() -> SimpleNamespace:
    """A ``genesis`` stand-in that records the kwargs of every morph."""
    morphs: dict[str, list[dict[str, Any]]] = {"Mesh": [], "URDF": []}

    class Morph:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            morphs[type(self).__name__].append(kwargs)

    class Mesh(Morph):
        pass

    class URDF(Morph):
        pass

    return SimpleNamespace(
        morphs=SimpleNamespace(Mesh=Mesh, URDF=URDF),
        surfaces=SimpleNamespace(Default=lambda **kwargs: kwargs),
        calls=morphs,
    )


@pytest.fixture()
def fake_genesis() -> SimpleNamespace:
    """Patch genesis, trimesh and robomat so a spawn needs no GPU and no package."""
    fake = _fake_genesis()
    with mock.patch.dict(
        sys.modules, {"genesis": fake, "trimesh": None, "robomat": None}
    ):
        yield fake


def test_spawn_urdf_passes_quat_and_fixed(
    tmp_path: Path, fake_genesis: SimpleNamespace
) -> None:
    """The URDF branch no longer drops ``quat`` nor hard-codes ``fixed``."""
    _make_urdf_class(tmp_path, "009_kettle", ("102730", "102738"), {"scale": [0.2]})
    scene = mock.Mock(side_effect=lambda morph, **kwargs: morph)
    quat = (1.0, 0.0, 0.0, 0.0)

    RoboTwinObjectLibrary(tmp_path).spawn_in_scene(
        scene, "009_kettle", pos=(0.1, 0.2, 0.3), index=102738, quat=quat, fixed=True
    )

    assert fake_genesis.calls["URDF"] == [
        {
            "file": str(tmp_path / "009_kettle" / "102738" / "mobility.urdf"),
            "pos": (0.1, 0.2, 0.3),
            "scale": 0.2,
            "fixed": True,
            "quat": quat,
        }
    ]
    assert scene.add_entity.call_count == 1


def test_spawn_defaults_to_a_free_body_without_quat(
    tmp_path: Path, fake_genesis: SimpleNamespace
) -> None:
    """Without arguments the asset is a free body with no spawn orientation."""
    _make_urdf_class(tmp_path, "009_kettle", ("102730",), {"scale": 0.5})
    scene = mock.Mock(side_effect=lambda morph, **kwargs: morph)

    RoboTwinObjectLibrary(tmp_path).spawn_in_scene(
        scene, "009_kettle", pos=(0.0, 0.0, 0.25)
    )

    call = fake_genesis.calls["URDF"][0]
    assert call["fixed"] is False
    assert "quat" not in call
    assert call["scale"] == 0.5


def test_spawn_urdf_rejects_anisotropic_scale(
    tmp_path: Path, fake_genesis: SimpleNamespace
) -> None:
    """gs.morphs.URDF takes one scale factor; three different ones are refused."""
    _make_urdf_class(tmp_path, "009_kettle", ("102730",), {"scale": [0.2, 0.4, 0.2]})
    scene = mock.Mock()
    with pytest.raises(ValueError, match="one uniform scale, got \\(0.2, 0.4, 0.2\\)"):
        RoboTwinObjectLibrary(tmp_path).spawn_in_scene(
            scene, "009_kettle", pos=(0.0, 0.0, 0.25)
        )
    scene.add_entity.assert_not_called()


@pytest.mark.parametrize("keep_scale", [False, True])
def test_spawn_urdf_keep_scale_skips_shrinking(
    tmp_path: Path, fake_genesis: SimpleNamespace, keep_scale: bool
) -> None:
    """A 1.8 m fridge is shrunk to 0.2 m unless its metadata says keep_scale."""
    metadata: dict[str, Any] = {"scale": [1.0, 1.0, 1.0]}
    if keep_scale:
        metadata["keep_scale"] = True
    _make_urdf_class(
        tmp_path,
        "040_fridge",
        ("900001",),
        metadata,
        bbox={"min": [-0.3, -0.3, 0.0], "max": [0.3, 0.3, 1.8]},
    )
    scene = mock.Mock(side_effect=lambda morph, **kwargs: morph)

    RoboTwinObjectLibrary(tmp_path).spawn_in_scene(
        scene, "040_fridge", pos=(0.0, 0.0, 0.0)
    )

    scale = fake_genesis.calls["URDF"][0]["scale"]
    if keep_scale:
        assert scale == 1.0
    else:
        assert scale * 1.8 == pytest.approx(0.20)


def test_spawn_glb_passes_fixed_and_quat(
    tmp_path: Path, fake_genesis: SimpleNamespace
) -> None:
    """The GLB branch takes ``fixed`` and ``quat`` as well."""
    _make_class(tmp_path, "021_cup", 1)
    scene = mock.Mock(side_effect=lambda morph, **kwargs: morph)

    RoboTwinObjectLibrary(tmp_path).spawn_in_scene(
        scene, "021_cup", pos=(0.0, 0.0, 0.25), fixed=True, quat=(0.0, 0.0, 0.0, 1.0)
    )

    call = fake_genesis.calls["Mesh"][0]
    assert call["fixed"] is True
    assert call["quat"] == (0.0, 0.0, 0.0, 1.0)
    assert call["convexify"] is True


@pytest.mark.skipif(not REAL_OBJECTS_DIR.is_dir(), reason="real assets not present")
def test_real_assets_first_instances() -> None:
    """Smoke test against the real RoboTwin object database."""
    lib = RoboTwinObjectLibrary(REAL_OBJECTS_DIR)
    classes = lib.list_classes()
    assert len(classes) > 100
    for class_name in classes:
        inst = lib.get_instance(class_name)
        assert inst.asset_path.is_file(), class_name
        assert all(s > 0 for s in inst.scale), class_name
