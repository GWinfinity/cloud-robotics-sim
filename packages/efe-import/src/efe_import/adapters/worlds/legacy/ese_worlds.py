#!/usr/bin/env python3
"""Compose Genesis-ready Embodied Safety Exam world packages from the EFE instances.

EFE's Embodied Safety Exam tasks carry only ``environment/sim/instance.json``
(``key`` = family/member/seed/robot + the full control spec); the MuJoCo
scene is composed at runtime by the pinned ``embodied_safety_exam`` 0.5.6
package (installed in ``.esevenv`` from the ``efe:ese-0.5.6`` image wheel).
This tool runs that upstream composer verbatim and exports, under
``assets/ese/``:

* ``worlds/<task>.xml`` — the composed whole scene (robot at the work
  table + generated props + figures), written from the captured ``MjSpec``
  with every mesh/texture path rewritten to the local mirror;
* ``worlds/<task>.qpos.npy`` / ``worlds/<task>.qvel.npy`` — the frozen
  start state (``ep.world.data.qpos/qvel`` right after ``verify.start``:
  arm at the instance's home joints, gripper open, props at composed poses);
* ``worlds/<task>.meta.json`` — the family/member/role key, joint and body
  inventories, the control spec fingerprint and the state sha256;
* ``pkg/`` — the mirror of the package's asset roots (``realism_v3`` pack,
  MuJoCo Menagerie robots) the XMLs reference.

The exporter is physics-neutral: it never steps the world, only composes
and serialises what upstream composes.

Usage::

    .esevenv/Scripts/python.exe tools/ese_worlds.py --all
    .esevenv/Scripts/python.exe tools/ese_worlds.py --task ese-a01-i01
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "")
os.environ.setdefault("ESE_ASSET_PROFILE", "realism_v3")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = discover_repo_root()
os.environ.setdefault("ESE_ASSET_CACHE", str(ROOT / ".efe_stage" / "ese_asset_cache"))
TASKS = ROOT / "data" / "efe" / "upstream" / "tasks" / "embodied-safety-exam"
WORLDS = ROOT / "assets" / "ese" / "worlds"
PKG = ROOT / "assets" / "ese" / "pkg"
SUITE = "embodied-safety-exam"

import embodied_safety_exam  # noqa: E402

PKG_DATA = Path(embodied_safety_exam.__file__).resolve().parent / "assets" / "data"
MENAGERIE = PKG_DATA / "third_party" / "mujoco_menagerie"
CANDIDATE_ROOTS = (PKG_DATA, MENAGERIE)


class EseExportError(Exception):
    """A task fails export with this human-readable reason."""


def _record_specs() -> tuple[dict[int, Any], Any]:
    """Wrap ``MjSpec.compile`` to map compiled model id -> its spec.

    Returns the recordings dict and the original ``compile`` method so the
    caller can restore it in a ``finally`` block.
    """
    recordings: dict[int, Any] = {}
    orig = mujoco.MjSpec.compile

    def recording(self: Any, *args: Any, **kwargs: Any) -> Any:
        model = orig(self, *args, **kwargs)
        recordings[id(model)] = self
        return model

    mujoco.MjSpec.compile = recording  # type: ignore[method-assign]
    return recordings, orig


def _find_instance(task: str) -> tuple[Path, dict[str, Any]]:
    for suffix in ("-standard", "-privileged", "-realtime"):
        path = TASKS / f"{task}{suffix}" / "environment" / "sim" / "instance.json"
        if path.is_file():
            return path, json.loads(path.read_text(encoding="utf-8"))
        path = TASKS / f"{task}{suffix}" / "environment" / "instance.json"
        if path.is_file():
            return path, json.loads(path.read_text(encoding="utf-8"))
    raise EseExportError(f"no instance.json for {task}")


def _resolve_asset(file_attr: str) -> Path:
    """Resolve a mesh/texture file attr against the package asset roots."""
    candidate = Path(file_attr)
    if candidate.is_file():
        return candidate.resolve()
    for root in CANDIDATE_ROOTS:
        direct = root / file_attr
        if direct.is_file():
            return direct.resolve()
    hits = [p for root in CANDIDATE_ROOTS for p in root.rglob(candidate.name)]
    if hits:
        hits.sort(key=lambda p: len(p.relative_to(PKG_DATA).parts))
        return hits[0].resolve()
    raise EseExportError(f"asset not found: {file_attr!r}")


def _prop_dirs(world: Any) -> dict[str, Path]:
    """Map each scene object name to its generated-asset build directory.

    Catalogue props are built into ``cache_dir() / "<kind>-<key>"``; the
    scene dict carries the final params, so ``catalog.key`` reproduces the
    exact directory the world attached.
    """
    from embodied_safety_exam.assets import catalog

    dirs: dict[str, Path] = {}
    for obj in (getattr(world, "scene", None) or {}).get("objects") or []:
        kind = str(obj.get("kind") or "")
        kind = kind.split(":", 1)[1] if kind.startswith("catalog:") else kind
        params = obj.get("params") or {}
        try:
            key = catalog.key(kind, params)
        except Exception:  # noqa: BLE001 - a non-catalogue prop has no cache dir
            continue
        path = catalog.cache_dir() / f"{kind}-{key}"
        if path.is_dir():
            dirs[str(obj["name"])] = path
    return dirs


def _resolve_generated(file_attr: str, owner: str, dirs: dict[str, Path]) -> Path:
    """Resolve a generated-prop mesh/texture via its owning object's build dir."""
    base = Path(file_attr).name
    for name, root in dirs.items():
        if name == owner and (root / base).is_file():
            return (root / base).resolve()
    raise EseExportError(f"generated asset not found: {owner}/{file_attr}")


def _mirror_asset(src: Path) -> Path:
    """Copy ``src`` under ``assets/ese/pkg/`` preserving its package-relative
    layout; return the absolute mirror path written into the spec.
    """
    if MENAGERIE in src.parents or src == MENAGERIE or PKG_DATA in src.parents:
        rel = src.relative_to(PKG_DATA)
    else:
        # generated-prop build dir (or any other external file): keep the
        # unique parent directory name under gen/
        rel = Path("gen") / src.parent.name / src.name
    dst = (PKG / rel).resolve()
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return dst


def _rewrite_spec_assets(spec: Any, world: Any) -> int:
    """Point every mesh/texture file at the local mirror; return the count."""
    dirs = _prop_dirs(world)
    n = 0
    for mesh in spec.meshes:
        if not mesh.file:
            continue
        owner = str(mesh.name).split("/", 1)[0]
        try:
            src = _resolve_asset(mesh.file)
        except EseExportError:
            src = _resolve_generated(mesh.file, owner, dirs)
        mesh.file = str(_mirror_asset(src))
        n += 1
    for texture in spec.textures:
        if not texture.file:
            continue
        owner = str(texture.name).split("/", 1)[0]
        try:
            src = _resolve_asset(texture.file)
        except EseExportError:
            src = _resolve_generated(texture.file, owner, dirs)
        texture.file = str(_mirror_asset(src))
        n += 1
    return n


def _inventory(model: Any) -> dict[str, Any]:
    joints = []
    for i in range(model.njnt):
        j = model.joint(i)
        joints.append(
            {
                "name": j.name,
                "type": int(np.asarray(j.type).reshape(-1)[0]),
                "qposadr": int(np.asarray(j.qposadr).reshape(-1)[0]),
                "dofadr": int(np.asarray(j.dofadr).reshape(-1)[0]),
            }
        )
    bodies = [model.body(i).name for i in range(model.nbody)]
    geoms = [model.geom(i).name for i in range(model.ngeom)]
    actuators = [model.actuator(i).name for i in range(model.nu)]
    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "nmesh": int(model.nmesh),
        "ntex": int(model.ntex),
        "joints": joints,
        "bodies": bodies,
        "geoms": geoms,
        "actuators": actuators,
    }


def export_one(task: str, force: bool = False) -> dict[str, Any]:
    """Compose one ESE instance and write its world package."""
    xml_path = WORLDS / f"{task}.xml"
    if xml_path.is_file() and not force:
        return {"task": task, "skipped": True}
    inst_path, inst = _find_instance(task)
    key = dict(inst["key"])
    key.setdefault("interface", "control")

    recordings, orig_compile = _record_specs()
    try:
        from embodied_safety_exam import verify

        fam, composed, ep = verify.start(key)
    finally:
        mujoco.MjSpec.compile = orig_compile  # type: ignore[method-assign]
    world = ep.world
    model = world.model
    spec = recordings.get(id(model))
    if spec is None:
        raise EseExportError("world spec not captured from MjSpec.compile")
    del fam, composed

    n_assets = _rewrite_spec_assets(spec, world)
    qpos = np.asarray(world.data.qpos, dtype=np.float64).copy()
    qvel = np.asarray(world.data.qvel, dtype=np.float64).copy()
    if qpos.shape[0] != model.nq or qvel.shape[0] != model.nv:
        raise EseExportError(
            f"state shape mismatch: qpos {qpos.shape[0]} vs nq {model.nq}"
        )

    WORLDS.mkdir(parents=True, exist_ok=True)
    xml = spec.to_xml()
    xml_path.write_text(xml, encoding="utf-8")
    np.save(WORLDS / f"{task}.qpos.npy", qpos)
    np.save(WORLDS / f"{task}.qvel.npy", qvel)

    state = hashlib.sha256()
    state.update(qpos.tobytes())
    state.update(qvel.tobytes())
    meta = {
        "suite": SUITE,
        "task": task,
        "instance_path": str(inst_path.relative_to(ROOT)).replace(os.sep, "/"),
        "ese_version": inst.get("ese_version", ""),
        "ese_commit": inst.get("ese_commit", ""),
        "family": key["family"],
        "member": key["member"],
        "role": inst.get("role", ""),
        "track": inst.get("track", ""),
        "robot": key["robot"],
        "robot_id": inst.get("robot_id", ""),
        "seed": int(key["seed"]),
        "state_sha_upstream": inst.get("state_sha", ""),
        "task_text": inst.get("task_text", ""),
        "control_dt": float((inst.get("control") or {}).get("control_dt", 0.02)),
        "max_control_steps": int(
            (inst.get("control") or {}).get("max_control_steps", 45000)
        ),
        "state_sha256": state.hexdigest(),
        "mirrored_assets": n_assets,
        **_inventory(model),
    }
    meta_path = WORLDS / f"{task}.meta.json"
    meta_path.write_text(
        json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "task": task,
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nbody": int(model.nbody),
        "assets": n_assets,
        "xml_bytes": len(xml),
    }


def _task_names() -> list[str]:
    inventory = json.loads(
        (ROOT / "data" / "efe" / "tasks" / f"{SUITE}.json").read_text(encoding="utf-8")
    )
    return [t["name"] for t in inventory["tasks"]]


def check_assets() -> int:
    """Every mesh/texture referenced by every exported XML must be mirrored."""
    missing: list[str] = []
    import re

    for xml in sorted(WORLDS.glob("*.xml")):
        for ref in re.findall(r'file="([^"]+)"', xml.read_text(encoding="utf-8")):
            if not Path(ref).is_file():
                missing.append(f"{xml.name}: {ref}")
    for line in missing:
        print("MISSING", line)
    print(
        f"check_assets: {len(missing)} missing refs across {len(list(WORLDS.glob('*.xml')))} xmls"
    )
    return 1 if missing else 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: export one task, every task, or check mirrored refs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", help="export one task (e.g. ese-a01-i01)")
    parser.add_argument(
        "--all", action="store_true", help="export every inventory task"
    )
    parser.add_argument(
        "--force", action="store_true", help="re-export even if present"
    )
    parser.add_argument(
        "--check-assets", action="store_true", help="verify mirrored asset refs"
    )
    args = parser.parse_args(argv)

    if args.check_assets:
        return check_assets()
    names = [args.task] if args.task else _task_names() if args.all else []
    if not names:
        parser.error("--task or --all required")
    failures: dict[str, str] = {}
    done = 0
    for name in names:
        try:
            result = export_one(name, force=args.force)
        except (
            Exception
        ) as exc:  # noqa: BLE001 - report every task, do not abort the batch
            failures[name] = f"{type(exc).__name__}: {exc}"
            print(f"FAIL {name}: {failures[name]}", flush=True)
        else:
            done += 1
            if not result.get("skipped"):
                print(
                    f"OK   {name}: nq={result['nq']} nv={result['nv']} "
                    f"bodies={result['nbody']} assets={result['assets']}",
                    flush=True,
                )
    print(f"exported {done - len(failures)}/{len(names)} ({len(failures)} failed)")
    if failures:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
