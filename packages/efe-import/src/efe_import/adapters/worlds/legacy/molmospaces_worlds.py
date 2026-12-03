#!/usr/bin/env python3
"""Export the MolmoSpaces EFE suite to whole-world MJCF packs.

MoLMoSpaces (molmo-spaces 0.2.9, MuJoCo 3.5.0) builds robot-household
episodes: an iTHOR/ProcTHOR scene XML plus a per-episode robot (Franka DROID
or Rainbow RB-Y1) attached and surgery applied through ``MjSpec`` before
compile.  This tool boots the pinned stack offline — the extracted
``efe:molmospaces-0.2.5`` image root, the Windows venv ``.msvenv`` (mujoco
3.5.0 / numpy 2.4.6 / torch cpu / warp-lang 1.17.0), and the R2-seeded
resource metadata under the image's ``opt/molmospaces`` — drives EFE's own
composition entry point (``rcb_molmospaces.Session``), captures the composed
spec at ``MjSpec.compile()`` (the same boundary kinder's exporter uses), and
exports per task:

* ``assets/molmospaces/worlds/<task>.xml``  the whole-world MJCF (house
  scene + robot + episode fixes), asset references rewritten into the local
  mirror;
* ``assets/molmospaces/worlds/<task>.qpos.npy`` / ``.qvel.npy``  the frozen
  initial state of the built episode;
* ``assets/molmospaces/worlds/<task>.meta.json``  family/episode/robot/
  horizon/layout/state_sha.

Scope (Phase 1): world + frozen state + nop gate + engine smoke; the
``molmospaces_verdict`` predicate is a nop-safe placeholder until upstream's
``judge_success()`` is bridged (Phase 2).

Usage::

    .msvenv/Scripts/python.exe tools/molmospaces_worlds.py --all
    .msvenv/Scripts/python.exe tools/molmospaces_worlds.py --task molmospaces-close-i00
    .msvenv/Scripts/python.exe tools/molmospaces_worlds.py --check-assets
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
IMAGE = STAGE / "molmospaces_base_root"
SP = IMAGE / "usr" / "local" / "lib" / "python3.11" / "site-packages"
RCB_DIR = IMAGE / "tmp" / "check"
MS_OPT = IMAGE / "opt" / "molmospaces"
UPSTREAM = ROOT / "data" / "efe" / "upstream" / "tasks" / "molmospaces"
OUT = ROOT / "assets" / "molmospaces"
WORLDS = OUT / "worlds"
MIRROR = OUT / "assets"

os.environ["MUJOCO_GL"] = "glfw"  # rcb defaults to egl (Linux-only)
os.environ["MLSPACES_ASSETS_DIR"] = str(MS_OPT / "assets")
os.environ["MLSPACES_CACHE_DIR"] = str(MS_OPT / "cache")
os.environ["MLSPACES_PINNED_ASSETS_FILE"] = str(MS_OPT / "pinned_assets.json")
os.environ["RCB_SESSION_LOG"] = ""
os.environ["NLTK_DATA"] = str(MS_OPT / "nltk_data")  # wordnet ships in the image

TASKS = [
    "molmospaces-close-i00",
    "molmospaces-navigate-to-i00",
    "molmospaces-open-door-i00",
    "molmospaces-open-i00",
    "molmospaces-pick-and-place-color-i00",
    "molmospaces-pick-and-place-i00",
    "molmospaces-pick-and-place-next-to-i00",
    "molmospaces-pick-i00",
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
    import rcb_molmospaces as rcb

    return rcb


def _capture_for(session) -> object:
    """The compiled spec whose model matches the live session model."""
    want = (int(session.model.nq), int(session.model.ngeom))
    for spec, model in reversed(_COMPILED):
        if (int(model.nq), int(model.ngeom)) == want:
            return spec
    raise ExportError(
        f"no compiled spec matched session model (nq,ngeom)={want}; "
        f"compile() calls={len(_COMPILED)}"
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


def _sanitize_classes(xml_text: str) -> str:
    """Rename MjSpec's attach-root marker class ``/`` for Genesis's quadrants
    compiler (it rejects the empty name after stripping the slash), and
    repair Unity-cross skyboxes whose gridlayout length disagrees with
    gridsize (upstream MuJoCo 3.5 under-enforced the check; 3.10 rejects).
    The 12-face cross maps to gridsize "3 4"."""
    out = xml_text.replace('<default class="/"', '<default class="__ROOT__"')
    out = out.replace(' class="/"', ' class="__ROOT__"')

    import re

    def _fix_grid(match: re.Match) -> str:
        element = match.group(0)
        size = re.search(r'gridsize="(\d+)\s+(\d+)"', element)
        layout = re.search(r'gridlayout="([^"]*)"', element)
        if not size or not layout:
            return element
        want = int(size.group(1)) * int(size.group(2))
        if len(layout.group(1)) == want:
            return element
        # Unity-cross skyboxes with a padded 12-char layout and a 2x4 face
        # grid: canonical MuJoCo layout is the six faces then dots.
        if want == 8:
            return re.sub(r'gridlayout="[^"]*"', 'gridlayout="LFRBUD.."', element)
        return element

    return re.sub(r"<texture[^>]*/>", _fix_grid, out)


def _rewrite_assets(xml_text: str, task: str, scene_dir: Path) -> tuple[str, int]:
    """Copy referenced files from the image into the mirror, rewrite refs.

    References resolve against the composed scene XML's own directory first
    (``FloorPlan20_physics/...`` / ``../objects/...`` styles), then the
    assets and cache roots.  Every resolved file must stay inside the image
    root; it is copied to ``assets/molmospaces/assets/<rel>`` and rewritten.
    """
    root = MS_OPT.resolve()
    search_bases = [scene_dir, MS_OPT / "assets", MS_OPT / "cache"]
    robots = MS_OPT / "assets" / "robots"
    if robots.is_dir():
        for p in robots.iterdir():
            if not p.is_dir():
                continue
            search_bases.append(p)
            search_bases.append(p / "assets")
            search_bases.append(MS_OPT / "cache" / "robots" / p.name)
            search_bases.append(MS_OPT / "cache" / "robots" / p.name / "assets")
    # Last resort: basename index over the robot + object trees (attach
    # flattens meshdir prefixes, so gripper meshes and objaverse textures
    # appear as bare filenames).
    by_name: dict[str, Path] = {}
    index_roots = (
        MS_OPT / "cache" / "robots",
        MS_OPT / "assets" / "robots",
        MS_OPT / "cache" / "objects",
        MS_OPT / "assets" / "objects",
    )
    for root_dir in index_roots:
        if root_dir.is_dir():
            for path in sorted(root_dir.rglob("*")):
                if path.is_file() and path.name not in by_name:
                    by_name[path.name] = path.resolve()
    tree = ET.ElementTree(ET.fromstring(xml_text))
    # MjSpec emits every top-level default as a sibling; MJCF wants exactly
    # one class-less top-level <default> (the implicit "main" — MuJoCo
    # forbids renaming it, and the quadrants compiler rejects an empty
    # name), so wrap all default siblings under a single main wrapper.
    root = tree.getroot()
    defaults = [c for c in root if c.tag == "default"]
    if len(defaults) > 1:
        wrapper = ET.Element("default")
        for el in defaults:
            root.remove(el)
            wrapper.append(el)
        root.insert(0, wrapper)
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
                        continue  # never mirror files outside the image root
                    candidate = trial
                    break
            if candidate is None and Path(value).name in by_name:
                candidate = by_name[Path(value).name]
            if candidate is None:
                raise ExportError(f"asset not found for {task}: {value}")
            key = str(candidate)
            if key not in seen:
                rel = candidate.relative_to(root).as_posix()
                dest = MIRROR / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(candidate, dest)
                # Reference relative to the world XML's own directory
                # (worlds/ and assets/ are siblings under assets/molmospaces/).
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
    before = len(_COMPILED)
    session = rcb.Session(str(instance_path))
    try:
        spec = _capture_for(session)
        import numpy as np

        qpos = np.array(session.data.qpos, dtype=np.float64)
        qvel = np.array(session.data.qvel, dtype=np.float64)
        if not (np.all(np.isfinite(qpos)) and np.all(np.isfinite(qvel))):
            raise ExportError(f"{task_name}: non-finite frozen state")
        if qpos.shape[0] != session.model.nq:
            raise ExportError(
                f"{task_name}: qpos {qpos.shape} != model.nq {session.model.nq}"
            )

        xml_text, n_assets = _rewrite_assets(
            _sanitize_classes(_xml_of(spec)),
            task_name,
            Path(session.ep.task.env.current_model_path).parent,
        )
        WORLDS.mkdir(parents=True, exist_ok=True)
        (WORLDS / f"{task_name}.xml").write_text(xml_text, encoding="utf-8")
        np.save(WORLDS / f"{task_name}.qpos.npy", qpos)
        np.save(WORLDS / f"{task_name}.qvel.npy", qvel)
        instance = json.loads(instance_path.read_text(encoding="utf-8"))
        state_sha = session.ep.state_sha()
        meta = {
            "benchmark": "molmospaces",
            "family": instance.get("family"),
            "episode": instance.get("episode"),
            "robot_config": instance.get("robot_config"),
            "policy_dt_ms": instance.get("policy_dt_ms"),
            "horizon": int(session.horizon),
            "state_sha": state_sha,
            "layout": session.ep.layout,
            "action_dim": int(session.ep.action_dim),
            "nq": int(session.model.nq),
            "nv": int(session.model.nv),
            "ngeom": int(session.model.ngeom),
            "timestep": float(session.model.opt.timestep),
        }
        (WORLDS / f"{task_name}.meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        compiled = len(_COMPILED) - before
        return f"{task_name}: nq={session.model.nq} assets={n_assets} compiles={compiled}"
    finally:
        session.close()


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
        v = np.load(WORLDS / f"{task_name}.qvel.npy")
        if v.shape != (info["nv"],):
            problems.append(f"qvel shape {v.shape} != nv {info['nv']} for {task_name}")
        if not info.get("state_sha"):
            problems.append(f"state_sha missing in {meta}")
    for problem in problems:
        print(f"ERROR {problem}")
    if not problems:
        print(f"OK {len(TASKS)} molmospaces world packs present")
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
            and "nv" in json.loads(
                (WORLDS / f"{name}.meta.json").read_text(encoding="utf-8")
            )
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
