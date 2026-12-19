"""Spawn smoke test for imported generated objects (GPU, one-off verification).

Loads every instance of a class from an objects dir via
``RoboTwinObjectLibrary.spawn_in_scene``, lets the objects settle on a plane,
and checks that every instance is physically sane.

Both library layouts are visited: GLB classes (``model_data<N>.json``) and
PartNet-Mobility classes (numeric sub-directories with a ``mobility.urdf``).
A URDF instance is spawned the way cabinets and appliances are used, with a
fixed base, and must stay where it was put with finite state; with
``--urdf-free-base`` it is spawned free instead and must rest at a plausible
height, like every GLB instance. A class with no loadable instance, or one
whose instances cannot all be spawned, is a failure. The script never reports
success over zero tested instances.

Usage:
    python scripts/smoke_imported_objects.py \
        --objects-dir outputs/import_smoke/objects --class-name 001_smoke-gen
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from cloud_robotics_sim.robotwin.object_library import (  # noqa: E402
    ObjectInstance,
    RoboTwinObjectLibrary,
)
from cloud_robotics_sim.utils.genesis_compat import get_genesis_backend  # noqa: E402

#: Resting height admitted for a URDF instance that ships no
#: ``bounding_box.json``. It admits the tallest furniture (about 2 m) and
#: still catches a body that was flung out of the scene.
URDF_FALLBACK_HEIGHT = 2.5

#: Default resting height admitted for a GLB instance that is shrunk by
#: ``normalize_scale``.
GLB_SHRUNK_HEIGHT = 0.20

#: How far the base of a fixed articulation may move while the scene settles,
#: in metres. A pinned base has no reason to move at all; this admits the
#: solver's contact round-off on the first steps.
BASE_DRIFT_TOLERANCE = 0.005

_SPAWN_HEIGHT = 0.25


class SmokeError(Exception):
    """The smoke test cannot be carried out for the class."""


@dataclass(frozen=True)
class SettleResult:
    """State of one discovered instance after the scene settled."""

    index: int
    z: float
    z_limit: float
    finite: bool
    ok: bool
    #: Why the instance failed, when the reason is not its resting state.
    error: str | None = None
    #: How far a fixed base moved; ``nan`` for an instance checked by height.
    drift: float = float("nan")


def discover_instances(lib: RoboTwinObjectLibrary, class_name: str) -> list[int]:
    """Return every instance of ``class_name`` in either library layout.

    Raises:
        SmokeError: The class has no loadable instance.
    """
    indices = lib.available_instance_indices(class_name)
    if not indices:
        raise SmokeError(f"class {class_name}: no loadable instance found")
    return indices


def height_limit(inst: ObjectInstance) -> float:
    """Upper bound on the plausible resting height of ``inst``, in metres."""
    if inst.kind == "urdf":
        bbox_path = inst.asset_path.parent / "bounding_box.json"
        try:
            bbox = json.loads(bbox_path.read_text(encoding="utf-8"))
            dims = [float(hi) - float(lo) for lo, hi in zip(bbox["min"], bbox["max"])]
        except (OSError, ValueError, TypeError, KeyError):
            return URDF_FALLBACK_HEIGHT
        return max(dims) * inst.scale[0]
    if inst.metadata.get("keep_scale"):
        return max(inst.scaled_extents)
    return GLB_SHRUNK_HEIGHT


def _base_qpos(qpos: Any) -> np.ndarray:
    """Return the flat pose vector of a single-environment entity."""
    values = qpos.detach().cpu().numpy() if hasattr(qpos, "detach") else qpos
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 2:  # Genesis returns (n_qs, n_envs) for a batched scene
        values = values[:, 0]
    return values.reshape(-1)


def settle_check(
    inst: ObjectInstance,
    qpos: Any,
    *,
    base_pos: Any = None,
    spawn_pos: tuple[float, float, float] | None = None,
) -> SettleResult:
    """Check one settled instance.

    Without ``base_pos`` the instance was free and is checked by its resting
    height. ``qpos`` is reported at the link (CoM) frame: tall items
    (``keep_scale``) legitimately rest standing upright, with the CoM up to
    about the full height. The plausible range is therefore "not sunk, not
    flung away": ``-0.05 < z < height_limit(inst)``.

    With ``base_pos`` and ``spawn_pos`` the instance has a fixed base: it must
    still be where it was put, within :data:`BASE_DRIFT_TOLERANCE`, and its
    whole state must be finite.
    """
    base = _base_qpos(qpos)
    finite = bool(np.isfinite(base).all())
    if base_pos is not None and spawn_pos is not None:
        position = _base_qpos(base_pos)[:3]
        finite = finite and bool(np.isfinite(position).all())
        drift = float(
            np.linalg.norm(position - np.asarray(spawn_pos, dtype=np.float64))
        )
        return SettleResult(
            index=inst.index,
            z=float(position[2]) if position.size == 3 else float("nan"),
            z_limit=BASE_DRIFT_TOLERANCE,
            finite=finite,
            ok=finite and drift <= BASE_DRIFT_TOLERANCE,
            drift=drift,
        )
    z = float(base[2]) if base.size > 2 else float("nan")
    z_limit = height_limit(inst)
    return SettleResult(
        index=inst.index,
        z=z,
        z_limit=z_limit,
        finite=finite,
        ok=finite and -0.05 < z < z_limit,
    )


def _report(result: SettleResult) -> None:
    """Print one result line; ``expand_object_library`` parses these."""
    status = "OK" if result.ok else "FAIL"
    reason = f" ({result.error})" if result.error else ""
    if np.isnan(result.drift):
        reading = f"z={result.z:.4f}"
    else:
        reading = f"fixed base drift={result.drift:.4f}"
    print(
        f"instance {result.index}: {reading} (limit {result.z_limit:.4f}) "
        f"finite={result.finite} -> {status}{reason}"
    )


def run_smoke(
    lib: RoboTwinObjectLibrary,
    class_name: str,
    indices: list[int],
    scene: Any,
    steps: int,
    *,
    urdf_fixed: bool = True,
) -> tuple[list[SettleResult], int]:
    """Spawn every instance, settle the scene and check each instance.

    A URDF instance is pinned in place unless ``urdf_fixed`` is ``False``; a
    GLB instance is always free. An instance that cannot be spawned is
    reported as a failure of its own instead of aborting the run, so one
    broken instance neither hides the state of the others nor drops it from
    the test.

    Args:
        lib: The object library.
        class_name: Class directory name.
        indices: Instances to test, as returned by :func:`discover_instances`.
        scene: A ``genesis.Scene`` that already holds the ground plane.
        steps: Simulation steps to let the objects settle.
        urdf_fixed: Spawn URDF instances with a fixed base and check that the
            base stays put; ``False`` spawns them free and checks their
            resting height.

    Returns:
        One result per entry of ``indices`` and the number of instances that
        were actually spawned and settled.
    """
    spawn_errors: dict[int, str] = {}
    spawned: dict[int, tuple[Any, ObjectInstance, tuple[float, float, float]]] = {}
    for position, index in enumerate(indices):
        x = 0.3 * position - 0.3 * (len(indices) - 1) / 2
        pos = (x, 0.0, _SPAWN_HEIGHT)
        try:
            inst = lib.get_instance(class_name, index=index)
            pinned = urdf_fixed and inst.kind == "urdf"
            entity = lib.spawn_in_scene(
                scene, class_name, index=index, pos=pos, fixed=pinned
            )
        except (OSError, ValueError, IndexError, KeyError) as exc:
            spawn_errors[index] = f"{type(exc).__name__}: {exc}"
            continue
        spawned[index] = (entity, inst, pos)
    scene.build()
    for _ in range(steps):
        scene.step()

    results: list[SettleResult] = []
    for index in indices:
        error = spawn_errors.get(index)
        if error is not None:
            result = SettleResult(
                index=index,
                z=float("nan"),
                z_limit=float("nan"),
                finite=False,
                ok=False,
                error=error,
            )
        else:
            entity, inst, pos = spawned[index]
            if urdf_fixed and inst.kind == "urdf":
                result = settle_check(
                    inst, entity.get_qpos(), base_pos=entity.get_pos(), spawn_pos=pos
                )
            else:
                result = settle_check(inst, entity.get_qpos())
        results.append(result)
        _report(result)
    return results, len(spawned)


def main(argv: list[str] | None = None) -> int:
    """Spawn all instances, settle the scene, and check every instance."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects-dir", required=True)
    parser.add_argument("--class-name", required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument(
        "--urdf-free-base",
        action="store_true",
        help="spawn URDF instances free and check their resting height "
        "instead of pinning them and checking that they stay put",
    )
    args = parser.parse_args(argv)

    import genesis as gs  # noqa: E402 - only the script itself needs Genesis

    get_genesis_backend("cuda")
    gs.init(backend=gs.gpu, logging_level="warning")

    lib = RoboTwinObjectLibrary(args.objects_dir)
    try:
        indices = discover_instances(lib, args.class_name)
        print(f"class {args.class_name}: instances {indices}")
        scene = gs.Scene(show_viewer=False)
        scene.add_entity(gs.morphs.Plane())
        results, tested = run_smoke(
            lib,
            args.class_name,
            indices,
            scene,
            args.steps,
            urdf_fixed=not args.urdf_free_base,
        )
    except (OSError, SmokeError, ValueError, IndexError, KeyError) as exc:
        print(f"FAILURE: {exc}")
        return 1
    if len(results) != len(indices):
        print(f"FAILURE: got {len(results)} results for {len(indices)} instances")
        return 1
    ok = all(result.ok for result in results)
    print(f"tested {len(indices)} instances, spawned {tested}, settled ok: {ok}")
    print("SUCCESS" if ok else "FAILURE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
