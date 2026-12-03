#!/usr/bin/env python3
"""Export the BiGym 2.0 (bigym2) EFE suite to whole-world MJCF packs.

BiGym 2.0 (bigym 1.0.0 at 93ad4b3, MuJoCo 3.8.1, CPU) is a bimanual
mobile-manipulation benchmark on Unitree G1: one official task
configuration per frozen instance, a deterministic 200-step controller
warm-up at reset, and the episode judged by upstream's
``bigym.loco.eval.is_success``.  This tool boots the pinned stack offline
— the extracted ``efe:bigym2-0.1.1`` image root (bigym package + robot /
prop assets), the ``efe:bigym2-files-0.5.0`` files image
(``rcb_bigym2.py``), and the Windows venv ``.bgvenv`` (mujoco 3.8.1 /
numpy 2.2.6 / onnxruntime 1.28.0) — then drives EFE's own composition
entry point (``rcb_bigym2.Session``), captures the composed spec at
``MjSpec.compile()`` when upstream composes through a spec (falling back
to the session's own model fields otherwise), and exports per task:

* ``assets/bigym2/worlds/<task>.xml``  the whole-world MJCF (scene + G1
  + props), asset references rewritten into the local mirror;
* ``assets/bigym2/worlds/<task>.qpos.npy`` / ``.qvel.npy``  the frozen
  post-warm-up state;
* ``assets/bigym2/worlds/<task>.meta.json``  task/seed/layout/horizon/
  state hash.

Scope (Phase 1): world + frozen state + nop gate + engine smoke; the
``bigym2_verdict`` predicate is a nop-safe placeholder until upstream's
``is_success`` is bridged (Phase 2).

Usage::

    .bgvenv/Scripts/python.exe tools/bigym2_worlds.py --all
    .bgvenv/Scripts/python.exe tools/bigym2_worlds.py --task bigym2-pick-box-i00
    .bgvenv/Scripts/python.exe tools/bigym2_worlds.py --check-assets
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = discover_repo_root()
STAGE = ROOT / ".efe_stage"
IMAGE = STAGE / "bigym2_base_root"
FILES = STAGE / "bigym2_files_root"
SP = IMAGE / "usr" / "local" / "lib" / "python3.12" / "site-packages"
RCB_DIR = FILES / "privileged" / "environment"
UPSTREAM = ROOT / "data" / "efe" / "upstream" / "tasks" / "bigym2"
OUT = ROOT / "assets" / "bigym2"
WORLDS = OUT / "worlds"
MIRROR = OUT / "assets"

os.environ["MUJOCO_GL"] = "glfw"  # rcb defaults to egl (Linux-only)
os.environ["RCB_SESSION_LOG"] = ""

TASKS = [
    "bigym2-dishwasher-close-i00",
    "bigym2-dishwasher-load-plates-i00",
    "bigym2-drawer-top-open-i00",
    "bigym2-flip-cup-i00",
    "bigym2-flip-cutlery-i00",
    "bigym2-move-two-plates-i00",
    "bigym2-pick-box-i00",
    "bigym2-put-cups-i00",
    "bigym2-reach-target-dual-i00",
    "bigym2-sandwich-remove-i00",
    "bigym2-saucepan-to-hob-i00",
    "bigym2-stack-blocks-i00",
    "bigym2-wall-cupboard-open-i00",
]

_FILE_ATTRS = {"file", "filename"}  # geom@mesh is an asset NAME, never a path

_COMPILED: list = []  # (spec, model) records from the patched compile()


class ExportError(Exception):
    """One task's export failed with this human-readable reason."""


def boot() -> None:
    """Image site-packages LAST so the venv's Windows wheels win."""
    if str(SP) not in sys.path:
        sys.path.append(str(SP))
    if str(RCB_DIR) not in sys.path:
        sys.path.insert(0, str(RCB_DIR))
    _patch_compile()


def _patch_compile() -> None:
    """Record every (spec, model) at the spec->model boundary."""
    import mujoco

    if getattr(mujoco.MjSpec, "_crs_patched", False):
        return
    original = mujoco.MjSpec.compile

    def patched(self):
        model = original(self)
        _COMPILED.append((self, model))
        return model

    mujoco.MjSpec.compile = patched
    mujoco.MjSpec._crs_patched = True


def _load_rcb():
    import rcb_bigym2 as rcb

    return rcb


def _capture_for(session) -> object:
    """The compiled spec whose model matches the live session model."""
    want = (int(session.model.nq), int(session.model.ngeom))
    for spec, model in reversed(_COMPILED):
        if (int(model.nq), int(model.ngeom)) == want:
            return spec
    raise ExportError(
        f"no compiled spec matched session model (nq,ngeom)={want}; "
        f"compile() calls={len(_COMPILED)} (upstream may compose without MjSpec)"
    )


def _xml_of(spec) -> str:
    if hasattr(spec, "to_xml"):
        return spec.to_xml()
    import tempfile

    import mujoco

    with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as handle:
        temp = handle.name
    try:
        mujoco.mj_saveLastXML(temp, spec)
        return Path(temp).read_text(encoding="utf-8")
    finally:
        Path(temp).unlink(missing_ok=True)


def _rewrite_assets(xml_text: str, task: str, scene_dir: Path) -> tuple[str, int]:
    """Copy referenced files from the image into the mirror, rewrite refs."""
    root = IMAGE.resolve()
    search_bases = [scene_dir, IMAGE / "opt", SP]
    by_name: dict[str, Path] = {}
    for asset_root in (IMAGE / "opt", SP / "bigym"):
        if asset_root.is_dir():
            for path in sorted(asset_root.rglob("*")):
                if path.is_file() and path.name not in by_name:
                    by_name[path.name] = path.resolve()
    tree = ET.ElementTree(ET.fromstring(xml_text))
    seen: dict[str, str] = {}
    for element in tree.getroot().iter():
        for attr in list(element.attrib):
            if attr not in _FILE_ATTRS:
                continue
            value = element.attrib[attr]
            if not value or value.startswith(("http://", "https://")):
                continue
            if value in seen:
                element.attrib[attr] = seen[value]
                continue
            candidate = None
            for base in search_bases:
                trial = (base / value).resolve()
                if trial.is_file():
                    try:
                        trial.relative_to(root)
                    except ValueError:
                        continue
                    candidate = trial
                    break
            if candidate is None and Path(value).name in by_name:
                candidate = by_name[Path(value).name]
            if candidate is None:
                raise ExportError(f"asset not found for {task}: {value}")
            key = str(candidate)
            if key not in seen:
                try:
                    rel = candidate.relative_to(root).as_posix()
                except ValueError:
                    rel = "_sp/" + candidate.relative_to(SP).as_posix()
                dest = MIRROR / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(candidate, dest)
                # Reference relative to the world XML's own directory
                # (worlds/ and assets/ are siblings under assets/bigym2/).
                seen[key] = Path(os.path.relpath(dest, WORLDS)).as_posix()
            element.attrib[attr] = seen[key]
    return ET.tostring(tree.getroot(), encoding="unicode"), len(seen)


def export_one(task_name: str) -> str:
    suite_dir = UPSTREAM / f"{task_name}-standard"
    instance_path = suite_dir / "environment" / "sim" / "instance.json"
    if not instance_path.is_file():
        raise ExportError(f"instance.json missing: {instance_path}")
    boot()
    rcb = _load_rcb()
    instance = json.loads(instance_path.read_text(encoding="utf-8"))
    episode = rcb.Episode(instance, image_cap=None)
    try:
        check = episode.instance_check(instance)
        if check["max_joint_dev"] > 5e-4:
            raise ExportError(
                f"{task_name}: rebuilt start state deviates from the frozen "
                f"instance by {check['max_joint_dev']:.3g} (>upstream "
                f"INSTANCE_TOL 5e-4 cross-kernel tolerance)"
            )
        spec = _capture_for(episode)
        import numpy as np

        qpos = np.array(episode.data.qpos, dtype=np.float64)
        qvel = np.array(episode.data.qvel, dtype=np.float64)
        if not (np.all(np.isfinite(qpos)) and np.all(np.isfinite(qvel))):
            raise ExportError(f"{task_name}: non-finite frozen state")
        if qpos.shape[0] != episode.model.nq:
            raise ExportError(
                f"{task_name}: qpos {qpos.shape} != model.nq {episode.model.nq}"
            )

        scene_dir = IMAGE / "opt"  # bigym assets live under the image opt tree
        xml_text, n_assets = _rewrite_assets(_xml_of(spec), task_name, scene_dir)
        WORLDS.mkdir(parents=True, exist_ok=True)
        (WORLDS / f"{task_name}.xml").write_text(xml_text, encoding="utf-8")
        np.save(WORLDS / f"{task_name}.qpos.npy", qpos)
        np.save(WORLDS / f"{task_name}.qvel.npy", qvel)
        status = {}
        for key in ("horizon", "action_dim"):
            if hasattr(episode, key):
                status[key] = getattr(episode, key)
        meta = {
            "benchmark": "bigym2",
            "task": instance.get("task"),
            "seed": instance.get("seed", 0),
            "layout": instance.get("layout", []),
            "instance_fidelity": {
                "exact": check["exact"],
                "scene_match": episode.t0_scene_sha
                == instance.get("t0", {}).get("scene_sha"),
                "max_joint_dev": check["max_joint_dev"],
                "tolerance": 5e-4,
                "note": (
                    "Windows onnxruntime kernels re-round the lower-body "
                    "controller warm-up; joints rebuild within upstream's "
                    "own golden-test tolerance (INSTANCE_TOL 5e-4, a "
                    "stand-in for CPU kernel differences), scene poses "
                    "differ within the same kernel variance"
                ),
            },
            "status": status,
            "nq": int(episode.model.nq),
            "nv": int(episode.model.nv),
            "ngeom": int(episode.model.ngeom),
            "timestep": float(episode.model.opt.timestep),
        }
        (WORLDS / f"{task_name}.meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return (
            f"{task_name}: nq={episode.model.nq} assets={n_assets} "
            f"exact={check['exact']} dev={check['max_joint_dev']:.1e} "
            f"compiles={len(_COMPILED)}"
        )
    finally:
        episode.close()


def check_assets() -> int:
    """Verify the exported packs are complete (no engine needed)."""
    import numpy as np

    problems: list[str] = []
    for task_name in TASKS:
        xml = WORLDS / f"{task_name}.xml"
        qpos = WORLDS / f"{task_name}.qpos.npy"
        qvel = WORLDS / f"{task_name}.qvel.npy"
        meta = WORLDS / f"{task_name}.meta.json"
        for path in (xml, qpos, qvel, meta):
            if not path.is_file():
                problems.append(f"missing: {path}")
        if problems:
            continue
        q = np.load(qpos)
        info = json.loads(meta.read_text(encoding="utf-8"))
        if q.shape != (info["nq"],):
            problems.append(f"qpos shape {q.shape} != nq {info['nq']} for {task_name}")
        v = np.load(qvel)
        if v.shape != (info["nv"],):
            problems.append(f"qvel shape {v.shape} != nv {info['nv']} for {task_name}")
    for problem in problems:
        print(f"ERROR {problem}")
    if not problems:
        print(f"OK {len(TASKS)} bigym2 world packs present")
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true", help="export every task")
    ap.add_argument("--task", help="one task name (…-i00)")
    ap.add_argument("--check-assets", action="store_true")
    args = ap.parse_args()

    if args.check_assets:
        return check_assets()
    names = list(TASKS) if args.all else [args.task]
    if not names or names == [None]:
        ap.error("--all or --task required")
    failures = 0
    for name in names:
        world_xml = WORLDS / f"{name}.xml"
        if (
            world_xml.is_file()
            and (WORLDS / f"{name}.qpos.npy").is_file()
            and (WORLDS / f"{name}.meta.json").is_file()
        ):
            print(f"[export] {name}: already exported, skip")
            continue
        try:
            print(f"[export] {export_one(name)}")
        except ExportError as error:
            print(f"[export] {name}: ERROR {error}", file=sys.stderr)
            failures += 1
        except Exception as error:
            print(f"[export] {name}: FATAL {type(error).__name__}: {error}")
            import traceback

            traceback.print_exc()
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
