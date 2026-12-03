#!/usr/bin/env python3
"""Export the KinDER (kinder) EFE suite to whole-world MJCF packs.

Each of the 5 TidyBot++ mobile-manipulation tasks is a kindergarden 0.2.5
gymnasium env (``kinder/<Family>3D-...-v0`` id from instance.json). This
tool boots the pinned stack offline — the ``kinder`` package comes from the
extracted ``efe:kinder-0.1.6`` image root, the Windows wheels (mujoco
3.3.7 / numpy 1.26.4 / gymnasium / opencv-headless / ...) from ``.kgvenv`` —
captures the composed world XML at the simulator boundary, and exports per
task:

* ``assets/kinder/worlds/<task>.xml``  the whole-world MJCF (kitchen scene +
  TidyBot++), asset references rewritten to the local mirror;
* ``assets/kinder/worlds/<task>.qpos.npy`` / ``.qvel.npy``  the frozen
  t = 0 state after ``env.reset(seed=instance.seed)``;
* ``assets/kinder/worlds/<task>.meta.json``  env_id/seed/steps/dims.

Upstream rendering is forced to GLFW (its osmesa/egl paths are Linux-only
and its ``disabled`` branch is broken upstream); the export itself needs no
rendering. Scope (Phase 1): world + frozen state + nop gate + engine smoke,
same contract as the other EFE suites; the success predicate is the
nop-safe ``kinder_verdict`` placeholder until the task-family predicates are
bridged (Phase 2).

Usage::

    .kgvenv/Scripts/python.exe tools/kinder_worlds.py --all
    .kgvenv/Scripts/python.exe tools/kinder_worlds.py --task kinder-sweep-simple-i01
    .kgvenv/Scripts/python.exe tools/kinder_worlds.py --check-assets
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = discover_repo_root()
STAGE = ROOT / ".efe_stage"
IMAGE_SP = (
    STAGE
    / "kinder_base_root"
    / "usr"
    / "local"
    / "lib"
    / "python3.12"
    / "site-packages"
)
UPSTREAM = ROOT / "data" / "efe" / "upstream" / "tasks" / "kinder"
OUT = ROOT / "assets" / "kinder"
WORLDS = OUT / "worlds"
ASSETS = OUT / "assets"

MUJOCO_DLL_SRC = ROOT / ".kgvenv" / "Lib" / "site-packages" / "mujoco" / "mujoco.dll"


class ExportError(Exception):
    """One task's export failed with this human-readable reason."""


def boot() -> None:
    """Make the image's kinder package importable on the Windows venv.

    The image is a Linux root: its compiled extensions must not shadow the
    venv's Windows wheels, so the image site-packages goes LAST on the path
    (pure-python ``kinder`` resolves there; numpy/cv2/mujoco resolve to the
    venv). kinder preloads ``<pkg>/dynamic3d/mujoco.dll`` on Windows — the
    Linux image has none, so the venv's binding DLL is copied in.
    """
    os.environ.setdefault("DISPLAY", ":0")
    if IMAGE_SP.is_dir() and str(IMAGE_SP) not in sys.path:
        sys.path.append(str(IMAGE_SP))
    dll = IMAGE_SP / "kinder" / "envs" / "dynamic3d" / "mujoco.dll"
    if not dll.is_file() and MUJOCO_DLL_SRC.is_file():
        dll.parent.mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copy2(MUJOCO_DLL_SRC, dll)
    # kinder forces MUJOCO_GL to osmesa/egl at import (Linux-only); patch the
    # module constant after import — its ``disabled`` branch is broken upstream
    import kinder.envs.dynamic3d.mujoco_utils as mu  # noqa: PLC0415

    mu._MUJOCO_GL = ""  # GLFW offscreen


def _instance(task_name: str) -> dict:
    for suffix in ("-standard", "-privileged", "-realtime"):
        p = UPSTREAM / f"{task_name}{suffix}" / "environment" / "sim" / "instance.json"
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    raise ExportError(f"instance.json 缺失: {task_name}")


def export_one(task_name: str) -> str:
    """Export one task's world pack; returns a short status string."""
    import mujoco  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    inst = _instance(task_name)
    env_id = inst["env_id"]
    seed = int(inst.get("seed", 0))

    import gymnasium as gym  # noqa: PLC0415
    import kinder  # noqa: PLC0415

    kinder.register_all_environments()

    # capture the composed world XML at the simulator boundary
    import kinder.envs.dynamic3d.mujoco_utils as mu  # noqa: PLC0415

    captured: list[str] = []
    orig_mjsim_init = mu.MjSim.__init__

    def _patched(self: object, xml_string: str, *a: object, **kw: object) -> None:
        captured.append(xml_string)
        orig_mjsim_init(self, xml_string, *a, **kw)

    mu.MjSim.__init__ = _patched
    try:
        env = gym.make(env_id)
        env.reset(seed=seed)
    finally:
        mu.MjSim.__init__ = orig_mjsim_init
    if not captured:
        raise ExportError("MjSim 未捕获世界 XML")
    raw = captured[-1]

    # walk to the genuine physics state
    e = env.unwrapped
    oc = getattr(e, "_object_centric_env", None)
    robot_env = getattr(oc, "_robot_env", None)
    sim = getattr(robot_env, "sim", None)
    if sim is None:
        raise ExportError("找不到 MjSim 状态载体")
    data = sim.data.mj_data
    model = sim.model.mj_model
    qpos = np.asarray(data.qpos).copy()
    qvel = np.asarray(data.qvel).copy()

    # rewrite asset refs to the local mirror
    root = ET.fromstring(raw)
    compiler = root.find("compiler")
    refs = [el for el in root.iter() if el.get("file")]
    if refs:
        task_assets = ASSETS / task_name
        task_assets.mkdir(parents=True, exist_ok=True)
        for el in refs:
            v = el.get("file").replace("\\", "/")
            base = v.rsplit("/", 1)[-1]
            src = next(IMAGE_SP.glob(f"**/{base}"), None)
            if src is None:
                raise ExportError(f"资产在镜像里找不到: {v}")
            dst = task_assets / base
            if not dst.is_file():
                import shutil

                shutil.copy2(src, dst)
            el.set("file", base)
        if compiler is None:
            compiler = ET.SubElement(root, "compiler")
        compiler.set("meshdir", task_assets.as_posix())
        compiler.set("texturedir", task_assets.as_posix())
    ET.indent(root, space="  ")
    xml = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(
        root, encoding="unicode"
    )

    m2 = mujoco.MjModel.from_xml_string(xml)
    if m2.nq != model.nq or m2.nv != model.nv:
        raise ExportError(f"回读维度不一致: nq {model.nq}->{m2.nq}")
    env.close()

    WORLDS.mkdir(parents=True, exist_ok=True)
    (WORLDS / f"{task_name}.xml").write_text(xml, encoding="utf-8")
    np.save(WORLDS / f"{task_name}.qpos.npy", qpos)
    np.save(WORLDS / f"{task_name}.qvel.npy", qvel)
    meta = {
        "task": task_name,
        "env_id": env_id,
        "seed": seed,
        "max_steps": int(inst.get("max_steps", 0)),
        "scene_sha": inst.get("scene_sha", ""),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nbody": int(model.nbody),
        "nmesh": int(model.nmesh),
        "note": (
            "渲染强制 GLFW（上游 osmesa/egl 为 Linux 专用）；判据占位 "
            "kinder_verdict（Phase 2 桥接）"
        ),
        "source": {"image": "efe:kinder-0.1.6", "pkg": "kindergarden 0.2.5"},
    }
    (WORLDS / f"{task_name}.meta.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return f"{task_name}: env={env_id} nq={model.nq} nmesh={model.nmesh}"


def check_assets() -> int:
    """Verify every exported world's asset files exist."""
    missing = 0
    for xml_path in sorted(WORLDS.glob("*.xml")):
        root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
        compiler = root.find("compiler")
        meshdir = (
            Path(compiler.get("meshdir"))
            if compiler is not None and compiler.get("meshdir")
            else Path(".")
        )
        for el in root.iter():
            f = el.get("file")
            if f and not (meshdir / f).is_file():
                print(f"MISSING {xml_path.name}: {f}")
                missing += 1
    print(f"asset check: {missing} missing")
    return 1 if missing else 0


def main() -> int:
    """CLI entry: --all / --task / --check-assets."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true", help="export every task")
    ap.add_argument("--task", help="one task name (…-iNN)")
    ap.add_argument("--check-assets", action="store_true")
    args = ap.parse_args()

    if args.check_assets:
        return check_assets()

    boot()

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
        f"exported {ok}/{len(names)} in {time.time() - t0:.0f}s; {len(failed)} failed"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
