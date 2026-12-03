#!/usr/bin/env python3
"""Export the Embodied Olympics - Fun EFE suite to whole-world MJCF packs.

Each of the 79 families' venue is composed at t = 0 by the pinned upstream
stack — the ``rfo`` framework (``efe:embodied-olympics-fun-files-0.5.0``)
driving the RoboOlympics robot library at revision g1-4 / h1-4
(``efe:embodied-olympics-fun-0.2.1``'s ``/opt/roboolympics``, MIT + BSD-3
provenance in ``assets/olympics-fun/README.md``).  This tool re-runs that
composition offline and exports, per task:

* ``assets/olympics-fun/worlds/<task>.xml``   the assembled whole-world MJCF
  (venue + Unitree G1/H1-2 robot + real hands + props, mesh ``file`` paths
  rewritten to the local robot mirror, MuJoCo's post-compile
  ``autoreset=disable`` baked back into the ``<option>`` flags);
* ``assets/olympics-fun/worlds/<task>.qpos.npy`` / ``.qvel.npy``  the frozen
  t = 0 state (``World.reset()`` places the rig at the task's start and the
  family's ``Task.reset`` puts/pins/launches the props; we snapshot
  ``MjData.qpos``/``qvel`` right after);
* ``assets/olympics-fun/worlds/<task>.meta.json``  family/robot/sha/dims.

Scope (Phase 1, same contract as the ESE port): the world + frozen state +
nop gate + engine smoke.  The per-step custom forces some families inject
(ski-snow friction, aerodynamics, the referee's verdict) are runtime MuJoCo
hooks of the upstream stack and do not survive a static MJCF export; the
success predicate is the nop-safe ``rfo_verdict`` placeholder until the
referee layer is ported (Phase 2, tracked in the KB notes).

The exporter needs the two image roots under ``.efe_stage`` (see
``.efe_stage/fetch_olympics_images.py``) and runs on the pinned
``mujoco==3.3.7`` (``.ofovenv``), matching ``instance.json``'s ``sim.mujoco``.

Usage::

    .ofovenv/Scripts/python.exe tools/olympics_worlds.py --all
    .ofovenv/Scripts/python.exe tools/olympics_worlds.py --task embodied-olympics-fun-sprint-i00
    .ofovenv/Scripts/python.exe tools/olympics_worlds.py --check-assets
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

ROOT = discover_repo_root()
STAGE = ROOT / ".efe_stage"
RFO_ROOT = STAGE / "olympics_files_root"
SIM_DIR = STAGE / "olympics_base_root" / "opt" / "roboolympics"
UPSTREAM = ROOT / "data" / "efe" / "upstream" / "tasks" / "embodied-olympics-fun"
OUT = ROOT / "assets" / "olympics-fun"
WORLDS = OUT / "worlds"
ROBOTS = OUT / "robots"

ROBOT_BODIES = ("unitree_g1", "unitree_h1")

#: Refs recorded in every meta (the KB ``source`` block repeats them).
RFO_REF = "efe:embodied-olympics-fun-files-0.5.0"
SIM_REF = "efe:embodied-olympics-fun-0.2.1 (roboolympics 7df999b3f, athletics-v3)"


class ExportError(Exception):
    """One task's export failed with this human-readable reason."""


def boot_env() -> None:
    """Make ``rfo``, ``rfo_task`` and the robot library importable."""
    os.environ["RFO_SIM_DIR"] = str(SIM_DIR)
    for p in (str(SIM_DIR), str(RFO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def mirror_robots() -> None:
    """Copy the two robots' MJCF meshes into the local asset mirror."""
    for body in ROBOT_BODIES:
        src = SIM_DIR / "bodies" / body / "meshes"
        dst = ROBOTS / body / "meshes"
        if dst.is_dir():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)


def _task_dir(task_name: str) -> Path:
    for suffix in ("-standard", "-privileged", "-realtime"):
        d = UPSTREAM / f"{task_name}{suffix}" / "environment" / "sim"
        if d.is_dir():
            return d
    raise ExportError(
        f"上游任务目录缺失: {task_name}（先镜像 tasks/embodied-olympics-fun）"
    )


def _load_family(sim_dir: Path, family: str):
    """Import the family Task (``rfo_task.py`` next to instance.json, else the
    framework's ``rfo.tasks.<family>`` — the upstream ``load_task`` order).
    """
    local = sim_dir / "rfo_task.py"
    if local.is_file():
        mod_name = "rfo_task_" + sim_dir.parent.parent.name.replace("-", "_")
        spec = importlib.util.spec_from_file_location(mod_name, local)
        if spec is None or spec.loader is None:
            raise ExportError(f"无法加载 {local}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod
    mod_name = f"rfo.tasks.{family.replace('-', '_')}"
    return importlib.import_module(mod_name)


def _patch_xml(xml: str, task_name: str) -> str:
    """Bake the post-compile tweaks back in and rewrite mesh paths."""
    root = ET.fromstring(xml)
    opt = root.find("option")
    if opt is None:
        opt = ET.Element("option")
        root.insert(0, opt)
    flag = opt.find("flag")
    if flag is None:
        flag = ET.SubElement(opt, "flag")
    if flag.get("autoreset") != "disable":
        flag.set("autoreset", "disable")
    asset = root.find("asset")
    meshes = asset.findall("mesh") if asset is not None else []
    stage_prefix = str(SIM_DIR / "bodies")
    n_rew = 0
    for m in meshes:
        f = m.get("file") or ""
        if not f:
            continue
        norm = f.replace("\\", "/")
        if not norm.startswith(stage_prefix.replace("\\", "/")):
            continue
        rel = Path(f).relative_to(Path(stage_prefix))
        if rel.parts[0] not in ROBOT_BODIES:
            continue
        new = PurePosixPath(ROBOTS.as_posix()) / PurePosixPath(*rel.parts)
        m.set("file", str(new))
        n_rew += 1
    if not n_rew:
        raise ExportError(
            f"{task_name}: 没有任何 mesh 路径被改写（ unexpected layout）"
        )
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(
        root, encoding="unicode"
    )


def export_one(task_name: str) -> str:
    """Export one task's world pack; returns a short status string."""
    import mujoco  # noqa: PLC0415  (pinned .ofovenv, after boot_env)

    sim_dir = _task_dir(task_name)
    instance = json.loads((sim_dir / "instance.json").read_text(encoding="utf-8"))
    mod = _load_family(sim_dir, instance.get("family", ""))
    task = mod.Task()

    from rfo.world import World  # noqa: PLC0415

    world = World(task, instance)
    xml = _patch_xml(world.xml, task_name)
    qpos = world.d.qpos.copy()
    qvel = world.d.qvel.copy()
    m = world.m

    # MuJoCo read-back validation against the rewritten asset paths.
    m2 = mujoco.MjModel.from_xml_string(xml)
    if m2.nq != m.nq or m2.nv != m.nv:
        raise ExportError(f"回读维度不一致: nq {m.nq}->{m2.nq}, nv {m.nv}->{m2.nv}")

    WORLDS.mkdir(parents=True, exist_ok=True)
    import numpy as np  # noqa: PLC0415

    xml_path = WORLDS / f"{task_name}.xml"
    xml_path.write_text(xml, encoding="utf-8")
    np.save(WORLDS / f"{task_name}.qpos.npy", qpos)
    np.save(WORLDS / f"{task_name}.qvel.npy", qvel)
    meta = {
        "task": task_name,
        "family": instance.get("family", task.name),
        "robot": instance.get("robot", world.robot_name),
        "category": instance.get("category", ""),
        "title": instance.get("title", ""),
        "state_sha": instance.get("t0", {}).get("state_sha", ""),
        "control_dt": instance.get("t0", {}).get("control_dt", 0.01),
        "time_limit_s": instance.get("time_limit_s", 0.0),
        "nq": int(m.nq),
        "nv": int(m.nv),
        "nu": int(m.nu),
        "nbody": int(m.nbody),
        "ngeom": int(m.ngeom),
        "nmesh": int(m.nmesh),
        "meshes_rewritten": True,
        "autoreset_disabled": True,
        "custom_forces": "runtime-only (not exported; see tools/olympics_worlds.py docstring)",
        "source": {"rfo": RFO_REF, "sim": SIM_REF, "mujoco": "3.3.7"},
    }
    (WORLDS / f"{task_name}.meta.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return f"{task_name}: robot={meta['robot']} nq={m.nq} nmesh={m.nmesh}"


def check_assets() -> int:
    """Verify every mesh file referenced by every exported world exists."""
    missing = 0
    for xml_path in sorted(WORLDS.glob("*.xml")):
        root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
        asset = root.find("asset")
        for m in asset.findall("mesh") if asset is not None else []:
            f = m.get("file")
            if f and not Path(f).is_file():
                print(f"MISSING {xml_path.name}: {f}")
                missing += 1
    print(f"asset check: {missing} missing")
    return 1 if missing else 0


def main() -> int:
    """CLI entry: --all / --task / --check-assets."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true", help="export every task")
    ap.add_argument("--task", help="one task name (…-i00)")
    ap.add_argument("--check-assets", action="store_true")
    args = ap.parse_args()

    if args.check_assets:
        return check_assets()

    boot_env()
    mirror_robots()

    if args.task:
        names = [args.task]
    elif args.all:
        names = sorted(
            p.parents[2].name[: -len("-standard")]
            for p in UPSTREAM.glob("*-standard/environment/sim/instance.json")
        )
    else:
        ap.error("one of --all/--task/--check-assets required")

    ok, failed = 0, {}
    t0 = time.time()
    for name in names:
        try:
            print(export_one(name), flush=True)
            ok += 1
        except Exception as exc:  # noqa: BLE001 -- keep going, report at end
            failed[name] = f"{type(exc).__name__}: {exc}"
            print(f"FAIL {name}: {failed[name]}", flush=True)
    print(
        f"exported {ok}/{len(names)} in {time.time() - t0:.0f}s; "
        f"{len(failed)} failed"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
