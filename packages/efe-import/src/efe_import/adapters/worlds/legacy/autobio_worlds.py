#!/usr/bin/env python3
"""Export the AutoBio EFE suite to whole-world MJCF packs.

AutoBio (autobio-bench/AutoBio @ 0850421, MuJoCo 3.3.0) is a biology-lab
benchmark: UR5e + Robotiq 2F-85 / ALOHA-2 arms, lab instruments (thermal
cycler/mixer, centrifuges), screw-capped tubes and a pipette.  This tool
boots the pinned stack offline — the AutoBio checkout on E:, the pinned
Windows venv ``.abvenv`` (mujoco 3.3.0 / numpy 2.4.6), and the import-time
shims under ``tools/autobio_stubs`` (``meshplane`` is a Linux-only binary
whose liquid state never enters the frozen qpos; ``toppra`` is expert-only)
— then drives EFE's own composition entry point (``rcb_autobio.Session``)
and exports per task:

* ``assets/autobio/worlds/<task>.xml``  the whole-world MJCF after
  ``Task.load()`` + the family ``prepare()`` surgery, with mesh/texture
  references rewritten into the local mirror;
* ``assets/autobio/worlds/<task>.qpos.npy`` / ``.qvel.npy``  the frozen
  ``t = 0`` state after ``reset(seed=instance.seed)``;
* ``assets/autobio/worlds/<task>.meta.json``  family/seed/rule/model_sha/
  init_sha/actuators/prompt.

Fidelity gate: structural — the world must compose on the pinned stack and
the seeded reset must reproduce; the byte hashes (``model_sha``/``init_sha``)
are recorded for provenance but cannot match on Windows (platform-level
``mj_saveModel`` bytes already diverge for plugin-free scenes), and the
mjlab plugin physics callbacks are approximations (Phase 2 refines them).  Scope (Phase 1): world + frozen state + nop
gate + engine smoke; the ``autobio_verdict`` predicate is a nop-safe
placeholder until the task-family ``check()`` bridge (Phase 2).

Usage::

    .abvenv/Scripts/python.exe tools/autobio_worlds.py --all
    .abvenv/Scripts/python.exe tools/autobio_worlds.py --task autobio-pipette-i00
    .abvenv/Scripts/python.exe tools/autobio_worlds.py --check-assets
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import importlib.util
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = discover_repo_root()
STUBS = ROOT / "tools" / "autobio_stubs"
UPSTREAM = ROOT / "data" / "efe" / "upstream" / "tasks" / "autobio"
CHECKOUT = Path(
    os.environ.get("AUTOBIO_CHECKOUT", r"E:\genesis-cloud-sim-assets\autobio-git")
)
AUTOBIO_ROOT = CHECKOUT / "autobio"
OUT = ROOT / "assets" / "autobio"
WORLDS = OUT / "worlds"
MIRROR = OUT / "assets"  # AutoBio model tree subset, rewritten refs point here

os.environ["MUJOCO_GL"] = "glfw"  # before mujoco import: osmesa/egl are Linux-only
os.environ["AUTOBIO_ROOT"] = str(AUTOBIO_ROOT)
os.environ["MPLBACKEND"] = "Agg"
os.environ["RCB_SESSION_LOG"] = ""

TASKS: dict[str, str] = {
    "autobio-insert-centrifuge-5430-i00": "insert_centrifuge_5430",
    "autobio-insert-i00": "insert",
    "autobio-pickup-i00": "pickup",
    "autobio-pipette-i00": "pipette",
    "autobio-screw-loose-i00": "screw_loose",
    "autobio-screw-tighten-i00": "screw_tighten",
    "autobio-thermal-cycler-close-i00": "thermal_cycler_close",
    "autobio-thermal-cycler-open-i00": "thermal_cycler_open",
    "autobio-thermal-mixer-i00": "thermal_mixer",
}

# XML attributes that reference files needing the mirror rewrite.
_FILE_ATTRS = {"file", "filename"}  # geom@mesh is an asset NAME, never a path


class ExportError(Exception):
    """One task's export failed with this human-readable reason."""


def boot() -> None:
    """Make shims + the AutoBio checkout importable in the pinned venv."""
    for path in (str(STUBS), str(AUTOBIO_ROOT)):
        if path not in sys.path:
            sys.path.insert(0, path)
    # Register the mjlab plugins (Linux .so only ships upstream) so the
    # scene XMLs parse on Windows; see mjlab_bridge for fidelity scope.
    import mjlab_bridge

    mjlab_bridge.register()


def _load_rcb(task_dir: Path):
    """Import the task's own rcb_autobio.py (EFE's composition entry point)."""
    path = task_dir / "environment" / "sim" / "rcb_autobio.py"
    spec = importlib.util.spec_from_file_location(
        f"rcb_autobio_{task_dir.name}", path
    )
    if spec is None or spec.loader is None:
        raise ExportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _task_dir(task_name: str) -> Path:
    suite = task_name.rsplit("-i", 1)[0]  # autobio-insert-i00 -> autobio-insert
    return UPSTREAM / f"{suite}-i00-standard"


def _xml_of(session) -> str:
    """Spec -> XML string (spec is the composed, pre-compile source of truth)."""
    spec = session.task.spec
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


def _merge_duplicate_defaults(root: ET.Element) -> None:
    """Merge sibling <default> elements with the same class name.

    MjSpec flattens includes/replicates into repeated same-name defaults
    (MuJoCo forbids sibling duplicates); the instances are template
    copies, so first-wins attribute merges preserve upstream intent.
    """

    def merge(parent: ET.Element) -> None:
        by_name: dict[str, ET.Element] = {}
        for child in list(parent):
            if child.tag == "default":
                name = child.get("class")
                if name is not None and name in by_name:
                    first = by_name[name]
                    for sub in list(child):
                        first.append(sub)
                    parent.remove(child)
                    continue
                if name is not None:
                    by_name[name] = child
            merge(child)

    merge(root)


def _rewrite_assets(xml_text: str, task: str) -> tuple[str, int]:
    """Copy referenced AutoBio files into the mirror and rewrite the XML.

    Mesh/texture/material references are resolved against the AutoBio
    ``model/`` tree; each file is copied to ``assets/autobio/assets/<rel>``
    and the reference is rewritten so the exported world is self-contained.
    Returns the rewritten XML and the number of mirrored files.
    """
    tree = ET.ElementTree(ET.fromstring(xml_text))
    _merge_duplicate_defaults(tree.getroot())
    seen: dict[Path, str] = {}
    for element in tree.getroot().iter():
        for attr in list(element.attrib):
            if attr not in _FILE_ATTRS:
                continue
            value = element.attrib[attr]
            if not value or value.startswith(("http://", "https://")):
                continue
            candidate = (AUTOBIO_ROOT / value).resolve()
            if not candidate.is_file():
                # resolve against the model tree root as well
                alt = (AUTOBIO_ROOT / "model" / value).resolve()
                candidate = alt if alt.is_file() else candidate
            if not candidate.is_file():
                # meshdir-rooted refs (autobio/assets is the meshdir base)
                alt = (AUTOBIO_ROOT / "assets" / value).resolve()
                candidate = alt if alt.is_file() else candidate
            if not candidate.is_file():
                raise ExportError(f"asset not found for {task}: {value}")
            if candidate not in seen:
                rel = candidate.relative_to(AUTOBIO_ROOT).as_posix()
                dest = MIRROR / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(candidate, dest)
                # Reference relative to the world XML's own directory
                # (worlds/ and assets/ are siblings under assets/autobio/).
                seen[candidate] = Path(os.path.relpath(dest, WORLDS)).as_posix()
            element.attrib[attr] = seen[candidate]
    return ET.tostring(tree.getroot(), encoding="unicode"), len(seen)


def export_one(task_name: str) -> str:
    family = TASKS[task_name]
    task_dir = _task_dir(task_name)
    instance_path = task_dir / "environment" / "sim" / "instance.json"
    if not instance_path.is_file():
        raise ExportError(f"instance.json missing: {instance_path}")
    boot()
    rcb = _load_rcb(task_dir)
    session = rcb.Session(instance=str(instance_path))
    try:
        # Byte-exact hashes are unachievable on Windows (platform-level
        # mj_saveModel bytes already diverge for plugin-free scenes), so
        # the gate is structural: the world must compose and the seeded
        # reset must reproduce.  The hashes are recorded for the record.
        model = session.model
        data = session.data
        import numpy as np

        qpos = np.array(data.qpos, dtype=np.float64)
        qvel = np.array(data.qvel, dtype=np.float64)
        if not (np.all(np.isfinite(qpos)) and np.all(np.isfinite(qvel))):
            raise ExportError(f"{task_name}: non-finite frozen state")
        if qpos.shape[0] != model.nq:
            raise ExportError(
                f"{task_name}: qpos {qpos.shape} != model.nq {model.nq}"
            )

        xml_text, n_assets = _rewrite_assets(_xml_of(session), task_name)
        WORLDS.mkdir(parents=True, exist_ok=True)
        (WORLDS / f"{task_name}.xml").write_text(xml_text, encoding="utf-8")
        np.save(WORLDS / f"{task_name}.qpos.npy", qpos)
        np.save(WORLDS / f"{task_name}.qvel.npy", qvel)
        instance = json.loads(instance_path.read_text(encoding="utf-8"))
        meta = {
            "benchmark": "autobio",
            "family": family,
            "seed": session.seed,
            "rule": session.rule,
            "model_sha": session.model_sha,
            "init_sha": session.init_sha,
            "instance_ok": session.instance_ok,
            "control_dt": instance.get("control_dt"),
            "n_action": len(instance.get("actuators", [])),
            "actuators": instance.get("actuators", []),
            "prompt": instance.get("prompt"),
            "robot": instance.get("robot") or _task_robot(task_name),
            "nq": int(model.nq),
            "nv": int(model.nv),
            "ngeom": int(model.ngeom),
            "timestep": float(model.opt.timestep),
        }
        (WORLDS / f"{task_name}.meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return f"{task_name}: nq={model.nq} assets={n_assets}"
    finally:
        session.close()


def _task_robot(task_name: str) -> str:
    path = ROOT / "data" / "efe" / "tasks" / "autobio.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for task in data["tasks"]:
        if task["name"] == task_name:
            return task["robot"]
    return "unknown"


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
        v = np.load(qvel)
        info = json.loads(meta.read_text(encoding="utf-8"))
        if q.shape != (info["nq"],):
            problems.append(f"qpos shape {q.shape} != nq {info['nq']} for {task_name}")
        if not (info.get("model_sha") and info.get("init_sha")):
            problems.append(f"hashes missing in {meta}")
    for problem in problems:
        print(f"ERROR {problem}")
    if not problems:
        print(f"OK {len(TASKS)} autobio world packs present")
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
        try:
            print(f"[export] {export_one(name)}")
        except ExportError as error:
            print(f"[export] {name}: ERROR {error}", file=sys.stderr)
            failures += 1
        except Exception as error:  # surface upstream faults with context
            print(f"[export] {name}: FATAL {type(error).__name__}: {error}")
            import traceback

            traceback.print_exc()
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
