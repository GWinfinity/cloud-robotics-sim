"""RoboTwin-OD object library loader.

The RoboTwin object database (``assets/robotwin/objects/objects/``) stores
~129 object classes as ``NNN_name/`` directories. Each class contains one
collision mesh + one metadata JSON **per scale instance**::

    001_bottle/
        collision/base0.glb      # instance 0 collision mesh (coacd convex set)
        collision/base1.glb      # instance 1
        model_data0.json         # instance 0 metadata (scale/center/extents)
        model_data1.json
        visual/                  # optional visual meshes

This module enumerates classes, picks one instance per class (default: the
first), and spawns it into a Genesis scene as a free rigid body.

Nine classes (e.g. ``009_kettle``) use a different, SAPIEN PartNet-Mobility
layout — numbered sub-directories containing an articulated ``mobility.urdf``::

    009_kettle/
        102730/
            mobility.urdf
            model_data.json
        102738/

Both layouts are supported; :meth:`RoboTwinObjectLibrary.get_instance` returns
an :class:`ObjectInstance` whose ``kind`` field is ``"glb"`` or ``"urdf"``.

An instance index comes from the directory layout in both cases: the ``N`` of
``model_dataN.json`` for GLB classes and the numeric sub-directory name for
PartNet-Mobility classes. It is therefore not a position. A URDF class with the
sub-directories ``102730`` and ``102738`` has the instances ``102730`` and
``102738``; passing ``1`` does not select the second one.
:meth:`~RoboTwinObjectLibrary.instance_indices` keeps its original meaning,
"GLB instances", and returns ``[]`` for a URDF class; code that must visit
every instance of a class of either layout calls
:meth:`~RoboTwinObjectLibrary.available_instance_indices`.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cloud_robotics_sim.robotwin.assets import ensure_for_path

logger = logging.getLogger(__name__)

__all__ = ["ObjectInstance", "RoboTwinObjectLibrary", "normalize_scale"]


def _resolve_robotwin_material(class_name: str) -> Any | None:
    """Resolve a RoboTwin class name to a Genesis Rigid material via robomat.

    Returns ``None`` if robomat is unavailable or no mapping is found, allowing
    the caller to fall back to Genesis defaults.
    """
    try:
        import robomat as rm
        from robomat.adapters.genesis import to_genesis
    except ImportError:
        logger.debug("robomat not installed; using default Genesis material")
        return None

    try:
        result = rm.resolve(class_name)
    except Exception:  # noqa: BLE001 - mapping failure is non-fatal
        logger.debug("robomat could not resolve %s; using default material", class_name)
        return None

    material = result.get("material")
    if material is None:
        return None

    try:
        return to_genesis(material, solver="rigid")
    except Exception as exc:  # noqa: BLE001 - adapter failure is non-fatal
        logger.debug(
            "robomat adapter failed for %s (%s): %s; using default material",
            class_name,
            material.id,
            exc,
        )
        return None


def normalize_scale(
    raw_height: float,
    scale: tuple[float, float, float],
    max_height: float = 0.35,
    target_height: float = 0.20,
) -> tuple[float, float, float]:
    """Shrink ``scale`` when the spawned object would be implausibly tall.

    Some RoboTwin classes ship no ``scale`` metadata (e.g. raw meshes ~2 m
    tall). If ``raw_height * scale`` exceeds ``max_height``, uniformly
    rescale so the object becomes ``target_height`` tall.

    ``raw_height`` is the mesh height in its own frame (glTF: Y extent).
    """
    height = raw_height * scale[1]
    if raw_height <= 0 or height <= max_height:
        return scale
    factor = target_height / height
    return (scale[0] * factor, scale[1] * factor, scale[2] * factor)


_CLASS_DIR_RE = re.compile(r"^\d{3}_")


def _urdf_instance_dirs(class_dir: Path) -> list[tuple[int, Path]]:
    """Numeric sub-directories holding a ``mobility.urdf``, sorted by number.

    A sub-directory whose name is not a number has no index and cannot be
    loaded. It is skipped with a warning rather than silently, because the
    license audit in ``tools/build_asset_manifest.py`` skips it too.
    """
    found: list[tuple[int, Path]] = []
    skipped: list[str] = []
    for sub in sorted(class_dir.iterdir()):
        if not sub.is_dir() or not (sub / "mobility.urdf").is_file():
            continue
        if sub.name.isdigit():
            found.append((int(sub.name), sub))
        else:
            skipped.append(sub.name)
    if skipped:
        logger.warning(
            "%s: instance directories %s are not numbers and cannot be loaded; "
            "rename them to numeric ids",
            class_dir.name,
            skipped,
        )
    return found


def _read_scale(raw: Any, class_name: str, index: int) -> tuple[float, float, float]:
    """Read the ``scale`` entry of a URDF instance's metadata as three numbers.

    A single number stands for uniform scaling. Three unequal numbers are
    returned unchanged: they describe an anisotropic scale that URDF loading
    cannot reproduce, and :meth:`RoboTwinObjectLibrary.spawn_in_scene` rejects
    them there.
    """
    label = f"{class_name} instance {index}"
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        raw = [raw]
    try:
        numbers = [float(value) for value in raw]
    except (TypeError, ValueError):
        raise ValueError(
            f"{label}: scale must be one or three numbers, got {raw!r}"
        ) from None
    if len(numbers) == 1:
        numbers = numbers * 3
    if len(numbers) != 3:
        raise ValueError(f"{label}: scale must be one or three numbers, got {raw!r}")
    if not all(math.isfinite(value) and value > 0.0 for value in numbers):
        raise ValueError(
            f"{label}: scale factors must be finite and positive, got {numbers}"
        )
    return (numbers[0], numbers[1], numbers[2])


@dataclass
class ObjectInstance:
    """One instance of a RoboTwin object class."""

    class_name: str
    index: int
    kind: str  # "glb" (rigid collision mesh) or "urdf" (PartNet-Mobility)
    asset_path: Path  # baseN.glb or mobility.urdf
    scale: tuple[float, float, float]
    center: tuple[float, float, float]
    extents: tuple[float, float, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def scaled_extents(self) -> tuple[float, float, float]:
        """Axis-aligned bounding-box size after applying ``scale``."""
        return tuple(e * s for e, s in zip(self.extents, self.scale))  # type: ignore[return-value]


class RoboTwinObjectLibrary:
    """Enumerates RoboTwin object classes and resolves instance assets."""

    def __init__(self, objects_dir: str | Path) -> None:
        self.objects_dir = Path(objects_dir)
        if not self.objects_dir.is_dir() and ensure_for_path(
            "objects", self.objects_dir
        ):
            logger.info("RoboTwin objects auto-downloaded to %s", self.objects_dir)
        if not self.objects_dir.is_dir():
            raise FileNotFoundError(f"objects dir not found: {self.objects_dir}")

    def list_classes(self) -> list[str]:
        """Return sorted class directory names (``001_bottle``, ...)."""
        return sorted(
            d.name
            for d in self.objects_dir.iterdir()
            if d.is_dir() and _CLASS_DIR_RE.match(d.name)
        )

    def _class_dir(self, class_name: str) -> Path:
        class_dir = self.objects_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"class dir not found: {class_dir}")
        return class_dir

    def instance_indices(self, class_name: str) -> list[int]:
        """GLB instance indices: the ``N`` of every ``model_data<N>.json``.

        The result is ``[]`` for a PartNet-Mobility class, so it cannot tell
        such a class from an empty one. Callers that must visit every instance
        of a class of either layout use
        :meth:`available_instance_indices`.
        """
        class_dir = self._class_dir(class_name)
        indices = []
        for path in class_dir.glob("model_data*.json"):
            match = re.search(r"model_data(\d+)\.json$", path.name)
            if match:
                indices.append(int(match.group(1)))
        return sorted(indices)

    def urdf_instance_indices(self, class_name: str) -> list[int]:
        """URDF instance indices: the numeric sub-directory names, sorted."""
        return [
            number for number, _ in _urdf_instance_dirs(self._class_dir(class_name))
        ]

    def available_instance_indices(self, class_name: str) -> list[int]:
        """Indices of every instance that :meth:`get_instance` can load.

        A GLB class yields its ``model_data<N>.json`` numbers and a
        PartNet-Mobility class its numeric sub-directory names. GLB instances
        take precedence when a class directory holds both layouts, as they do
        in :meth:`get_instance`.
        """
        glb = self.instance_indices(class_name)
        return glb if glb else self.urdf_instance_indices(class_name)

    def class_kind(self, class_name: str) -> str:
        """``"glb"`` for mesh instances, ``"urdf"`` for PartNet-Mobility dirs."""
        if self.instance_indices(class_name):
            return "glb"
        if self.urdf_instance_indices(class_name):
            return "urdf"
        raise FileNotFoundError(
            f"{class_name}: neither model_data*.json nor mobility.urdf found"
        )

    def instance_count(self, class_name: str) -> int:
        """Number of loadable instances of a class, in either layout."""
        return len(self.available_instance_indices(class_name))

    def get_instance(self, class_name: str, index: int | None = None) -> ObjectInstance:
        """Resolve one instance of ``class_name``.

        Args:
            class_name: Class directory name.
            index: Instance number (the ``N`` in ``baseN.glb`` /
                ``model_dataN.json``, or the numeric sub-directory of a
                PartNet-Mobility class). ``None`` selects the smallest available
                index — note some classes start at 1 rather than 0.

        Raises:
            FileNotFoundError: class dir / metadata / collision mesh missing.
            IndexError: instance index not available.
        """
        indices = self.instance_indices(class_name)
        if not indices:
            return self._get_urdf_instance(class_name, index)
        if index is None:
            index = indices[0]
        elif index not in indices:
            raise IndexError(
                f"{class_name}: instance {index} not available (have {indices})"
            )

        class_dir = self.objects_dir / class_name
        meta = json.loads(
            (class_dir / f"model_data{index}.json").read_text(encoding="utf-8")
        )
        glb_path = class_dir / "collision" / f"base{index}.glb"
        if not glb_path.is_file():
            raise FileNotFoundError(f"collision mesh not found: {glb_path}")

        return ObjectInstance(
            class_name=class_name,
            index=index,
            kind="glb",
            asset_path=glb_path,
            scale=tuple(float(x) for x in meta.get("scale", [1.0, 1.0, 1.0])),  # type: ignore[arg-type]
            center=tuple(float(x) for x in meta.get("center", [0.0, 0.0, 0.0])),  # type: ignore[arg-type]
            extents=tuple(float(x) for x in meta.get("extents", [0.0, 0.0, 0.0])),  # type: ignore[arg-type]
            metadata=meta,
        )

    def _get_urdf_instance(self, class_name: str, index: int | None) -> ObjectInstance:
        """Resolve a PartNet-Mobility (``mobility.urdf``) instance.

        ``index`` is the numeric sub-directory name, and so is the ``index``
        of the result; ``None`` selects the smallest available one.
        """
        instances = _urdf_instance_dirs(self._class_dir(class_name))
        if not instances:
            raise FileNotFoundError(
                f"{class_name}: no collision/baseN.glb and no mobility.urdf"
            )
        if index is None:
            index = instances[0][0]
        sub = next((path for number, path in instances if number == index), None)
        if sub is None:
            raise IndexError(
                f"{class_name}: urdf instance {index} not available "
                f"(have {[number for number, _ in instances]})"
            )
        meta_path = sub / "model_data.json"
        meta: dict[str, Any] = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.is_file()
            else {}
        )
        return ObjectInstance(
            class_name=class_name,
            index=index,
            kind="urdf",
            asset_path=sub / "mobility.urdf",
            scale=_read_scale(meta.get("scale", 1.0), class_name, index),
            center=(0.0, 0.0, 0.0),
            extents=(0.0, 0.0, 0.0),
            metadata=meta,
        )

    def spawn_in_scene(
        self,
        scene: Any,
        class_name: str,
        pos: tuple[float, float, float],
        index: int | None = None,
        quat: tuple[float, float, float, float] | None = None,
        friction: float = 0.8,
        fixed: bool = False,
    ) -> Any:
        """Spawn the instance into a Genesis scene.

        An instance whose metadata sets ``keep_scale`` is spawned at its
        metadata scale. Otherwise an implausibly tall object is shrunk to the
        target height of :func:`normalize_scale`.

        Args:
            scene: A ``genesis.Scene`` (entities are added before ``build``).
            class_name: Class directory name.
            pos: Spawn position (place slightly above the support surface and
                let the object settle under gravity).
            index: Instance number within the class (``None`` = first available).
            quat: Optional spawn quaternion ``(w, x, y, z)``.
            friction: Contact friction coefficient.
            fixed: Pin the asset in place instead of spawning it as a free body.

        Returns:
            The created Genesis entity.

        Raises:
            ValueError: A URDF instance declares an anisotropic scale, which
                ``gs.morphs.URDF`` cannot apply.
        """
        import genesis as gs  # local import: keeps module importable without GPU

        inst = self.get_instance(class_name, index)
        material = _resolve_robotwin_material(class_name)
        surface = gs.surfaces.Default(roughness=0.6)
        if inst.kind == "urdf":
            if len(set(inst.scale)) != 1:
                raise ValueError(
                    f"{class_name} instance {inst.index}: gs.morphs.URDF takes one "
                    f"uniform scale, got {inst.scale}"
                )
            urdf_scale = inst.scale[0]
            bbox_path = inst.asset_path.parent / "bounding_box.json"
            if not inst.metadata.get("keep_scale") and bbox_path.is_file():
                try:
                    bb = json.loads(bbox_path.read_text(encoding="utf-8"))
                    dims = [
                        float(hi) - float(lo) for lo, hi in zip(bb["min"], bb["max"])
                    ]
                    urdf_scale = normalize_scale(max(dims), inst.scale)[0]
                except Exception:  # noqa: BLE001 - keep original scale
                    pass
            kwargs: dict[str, Any] = {
                "file": str(inst.asset_path),
                "pos": pos,
                "scale": urdf_scale,
                "fixed": fixed,
            }
            if quat is not None:
                kwargs["quat"] = quat
            return scene.add_entity(
                gs.morphs.URDF(**kwargs),
                material=material,
                surface=surface,
            )
        scale = inst.scale
        if not inst.metadata.get("keep_scale"):
            try:
                import trimesh

                # conservative proxy: shrink if ANY dimension is implausible
                raw_height = float(max(trimesh.load(str(inst.asset_path)).extents))
                scale = normalize_scale(raw_height, inst.scale)
            except Exception:  # noqa: BLE001 - keep original scale on any failure
                pass
        kwargs = {
            "file": str(inst.asset_path),
            "pos": pos,
            "scale": scale,
            "fixed": fixed,
            "convexify": True,
        }
        if quat is not None:
            kwargs["quat"] = quat
        return scene.add_entity(
            gs.morphs.Mesh(**kwargs),
            material=material,
            surface=surface,
        )
