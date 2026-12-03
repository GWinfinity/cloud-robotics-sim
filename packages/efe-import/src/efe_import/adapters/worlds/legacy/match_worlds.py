#!/usr/bin/env python3
"""Export the Embodied Olympics - Match EFE suite to whole-world MJCF packs.

Match runs the "legacy" RoboOlympics service stack: a per-sport plugin
(``RO_PLUGIN``) builds a ``Match`` object whose engine loads a static scene
XML (e.g. ``bm_scene.xml``) and integrates the ball/shuttle itself. There is
no per-task instance.json — the task's world is selected by ``RO_*`` env vars
(compose file) plus the task's own ``sport/`` overlay, assembled into ``/srv``
exactly as the task's ``environment/sim/Dockerfile`` COPYs it.

This tool reproduces that assembly offline (Dockerfile-driven: task sim dir +
every ``COPY --from`` from the extracted image roots), builds the genuine
plugin Match via ``core.episode.load_plugin`` + ``SPORT.build(cfg)``
(``core.serve.config_from_env``), then exports per task:

* ``assets/olympics-match/worlds/<task>.xml``  the compiled whole world via
  ``mj_saveLastXML`` (meshdir rewritten to the local assets mirror);
* ``.qpos.npy`` / ``.qvel.npy``  the frozen t = 0 hold state;
* ``.meta.json``  sport/format/seed/level and the world object's path.

Scope (Phase 1): world + frozen state + nop gate + engine smoke, same
contract as the other EFE suites. The scripted opponents and ball
integrators are runtime layers of the upstream stack and do not survive a
static export; the success predicate is the nop-safe ``match_verdict``
placeholder until the referee layer is bridged (Phase 2, same
``efe_judge`` pattern as the other suites).

Runs on the pinned ``mujoco==3.3.7`` (``.ofovenv``).

Usage::

    .ofovenv/Scripts/python.exe tools/match_worlds.py --all
    .ofovenv/Scripts/python.exe tools/match_worlds.py --task embodied-olympics-match-badminton-duelrl-i01
    .ofovenv/Scripts/python.exe tools/match_worlds.py --check-assets
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import json
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = discover_repo_root()
STAGE = ROOT / ".efe_stage"
UPSTREAM = ROOT / "data" / "efe" / "upstream" / "tasks" / "embodied-olympics-match"
OUT = ROOT / "assets" / "olympics-match"
WORLDS = OUT / "worlds"
ASSETS = OUT / "assets"
SRV_STAGE = STAGE / "match_srv"

#: image repo-tag -> extracted root under .efe_stage (None: skip that image)
IMAGE_ROOTS = {
    "embodied-olympics-match-0.1.0": STAGE / "match_base_root",
    "embodied-olympics-match-files-0.3.0": STAGE / "match_files_root",
    "embodied-olympics-match-soccer-0.1.0": STAGE / "match_soccer_root",
    "embodied-olympics-match-tabletennisg1-0.1.0": STAGE / "match_tt_g1_root",
    "standard-files-0.4.1": None,
    "roboengineer-files-0.3.0": None,
}

COPY_RE = re.compile(r"^COPY\s+(.*)$")


def _parse_copy(line: str) -> tuple[str | None, list[str], str] | None:
    """One COPY directive: (image, sources, dest). Multi-source aware."""
    m = COPY_RE.match(line.strip())
    if not m:
        return None
    tokens = m.group(1).split()
    image = None
    if tokens and tokens[0].startswith("--from="):
        image = tokens[0][len("--from=") :]
        tokens = tokens[1:]
    if len(tokens) < 2:
        return None
    return image, tokens[:-1], tokens[-1]


ENV_RE = re.compile(r"^\s+([A-Z][A-Z0-9_]*):\s*[\"']?([^\"'\n]*)[\"']?\s*$")


class ExportError(Exception):
    """One task's export failed with this human-readable reason."""


def _task_dir(task_name: str) -> Path:
    for suffix in ("-standard", "-privileged", "-realtime"):
        d = UPSTREAM / f"{task_name}{suffix}"
        if d.is_dir():
            return d
    raise ExportError(f"上游任务目录缺失: {task_name}")


def _parse_dockerfile(task: Path) -> list[tuple[str | None, str, str]]:
    """Return the COPY directives of environment/sim/Dockerfile."""
    path = task / "environment" / "sim" / "Dockerfile"
    if not path.is_file():
        raise ExportError("environment/sim/Dockerfile 缺失")
    lines = path.read_text(encoding="utf-8").splitlines()
    joined: list[str] = []
    buf = ""
    for line in lines:
        s = line.rstrip()
        if s.endswith("\\"):
            buf += s[:-1] + " "
        else:
            joined.append(buf + s)
            buf = ""
    out = []
    for line in joined:
        parsed = _parse_copy(line)
        if parsed:
            out.append(parsed)
    return out


def _parse_compose_env(task: Path) -> dict[str, str]:
    """RO_*/RCB_* environment of the sim service (docker-compose.yaml)."""
    path = task / "environment" / "docker-compose.yaml"
    env: dict[str, str] = {}
    if not path.is_file():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        m = ENV_RE.match(line)
        if m and (m.group(1).startswith("RO_") or m.group(1).startswith("RCB_")):
            env[m.group(1)] = m.group(2)
    return env


def assemble_srv(task_name: str, task: Path) -> Path:
    """Materialize the container's filesystem for one task (idempotent).

    The stage root mimics the container root: ``COPY`` destinations keep
    their absolute path under the stage (``/srv/...`` -> ``<stage>/srv/...``,
    ``/opt/...`` -> ``<stage>/opt/...``).
    """
    stage = SRV_STAGE / task_name
    marker = stage / ".assembled"
    if marker.is_file():
        return stage
    if stage.is_dir():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    srv = stage / "srv"
    # 1) the base image's own baked trees (/srv, /opt) come first; the
    #    task's files and the COPY directives layer on top
    dockerfile = (task / "environment" / "sim" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    from_m = re.search(r"^FROM\s+ghcr\.io/mll-lab-nu/efe:(\S+)", dockerfile, re.M)
    if from_m:
        base_root = IMAGE_ROOTS.get(from_m.group(1).split("@")[0].rsplit(":", 1)[-1])
        if base_root is not None and base_root.is_dir():
            for tree in ("srv", "opt"):
                src_t = base_root / tree
                if src_t.is_dir():
                    shutil.copytree(src_t, stage / tree, dirs_exist_ok=True)
    srv.mkdir(parents=True, exist_ok=True)
    sim = task / "environment" / "sim"
    for src in sim.iterdir():
        if src.is_dir():
            shutil.copytree(src, srv / src.name, dirs_exist_ok=True)
        else:
            shutil.copy2(src, srv / src.name)
    for image, srcs, dst in _parse_dockerfile(task):
        if image is None:
            continue  # `COPY . /srv/` already handled
        tag = image.split("@", 1)[0].rsplit(":", 1)[-1]
        root = IMAGE_ROOTS.get(tag)
        if root is None or not root.is_dir():
            continue
        for src in srcs:
            src_p = root / src.lstrip("/")
            if not src_p.exists():
                continue
            dst_p = stage / dst.lstrip("/")
            # trailing slash or several sources: dest is a directory
            dst_is_dir = dst.endswith("/") or len(srcs) > 1
            if src_p.is_dir():
                target_dir = dst_p
                target_dir.mkdir(parents=True, exist_ok=True)
                for child in src_p.iterdir():
                    target = target_dir / child.name
                    if child.is_dir():
                        if target.is_dir():
                            shutil.rmtree(target)
                        shutil.copytree(child, target)
                    elif not target.is_file():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(child, target)
            else:
                target = dst_p / src_p.name if dst_is_dir else dst_p
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_p, target)
    # scene asset absolute paths (e.g. soccer's /opt/sai_t1) are container
    # paths; rewrite them into this stage so the engine parses on Windows
    for xml_path in stage.rglob("*.xml"):
        try:
            text = xml_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if "/opt/" not in text and "/srv/" not in text:
            continue
        fixed = re.sub(
            r'"/(opt|srv)/',
            lambda m: '"' + (stage / m.group(1)).as_posix() + "/",
            text,
        )
        if fixed != text:
            xml_path.write_text(fixed, encoding="utf-8")
    # scene assets: the files image keeps meshes under shared/…/scene/assets
    # while the XMLs live under privileged/…/scene; merge assets next to any
    # scene dir that lacks them
    for scene in stage.rglob("scene"):
        if not scene.is_dir():
            continue
        if (scene / "assets").is_dir():
            continue
        for cand in stage.rglob("assets"):
            if cand.is_dir() and cand.parent.name == "scene":
                shutil.copytree(cand, scene / "assets")
                break
    marker.write_text("ok", encoding="utf-8")
    # bodies backfill: the full RoboOlympics bodies package (servo/trajopt/
    # load_body) lives in the files image; a task that COPYs only a subset
    # still needs the whole package for its plugin's imports
    bodies_full = STAGE / "match_files_root" / "sim" / "bodies"
    bodies_dst = srv / "bodies"
    if bodies_full.is_dir():
        bodies_dst.mkdir(parents=True, exist_ok=True)
        for child in bodies_full.iterdir():
            target = bodies_dst / child.name
            if child.is_dir():
                if not target.is_dir():
                    shutil.copytree(child, target)
            elif not target.is_file():
                shutil.copy2(child, target)
    return stage


def _find_world(match: object, stage: Path) -> tuple[object, object]:
    """Locate the (MjModel, MjData) pair inside a built Match."""
    seen: set[int] = set()
    stage_roots = (str(stage).replace("\\", "/"),)

    def _suite(obj: object) -> bool:
        """Descend into stage-defined objects; skip KNOWN-foreign library
        objects (torch lazy attrs, numpy). Module-less classes (the plugin
        is exec'd without sys.modules registration) are allowed.
        """
        mod = sys.modules.get(type(obj).__module__)
        mf = getattr(mod, "__file__", None)
        if mf is None:
            return True
        return str(mf).replace("\\", "/").startswith(stage_roots)

    def scan(obj: object) -> tuple[object, object] | None:
        if id(obj) in seen or isinstance(obj, (str, bytes, int, float, bool)):
            return None
        seen.add(id(obj))
        if not _suite(obj):
            return None
        try:
            m = getattr(obj, "m", None) or getattr(obj, "model", None)
            d = getattr(obj, "d", None) or getattr(obj, "data", None)
        except Exception:  # noqa: BLE001 -- foreign attrs may trigger lazy init
            return None
        if m is not None and d is not None and hasattr(m, "nq") and hasattr(d, "qpos"):
            return (m, d)
        for v in vars(obj).values() if hasattr(obj, "__dict__") else []:
            if isinstance(v, dict):
                for x in v.values():
                    r = scan(x)
                    if r:
                        return r
            elif isinstance(v, (list, tuple)):
                for x in v:
                    r = scan(x)
                    if r:
                        return r
            elif hasattr(v, "__dict__"):
                r = scan(v)
                if r:
                    return r
        return None

    found = scan(match)
    if found is None:
        raise ExportError("Match 对象里找不到 (m, d) 物理世界")
    return found


def _scene_only_world(sport_name: str) -> tuple[object, object]:
    """Build the world for a rules-only sport from its scene_xml() module."""
    import inspect  # noqa: PLC0415

    import mujoco  # noqa: PLC0415

    for mod in list(sys.modules.values()):
        if mod is None or getattr(mod, "__name__", "") != sport_name:
            continue
        scene_xml = getattr(mod, "scene_xml", None)
        if scene_xml is None:
            continue
        try:
            params = inspect.signature(scene_xml).parameters
            xml = scene_xml(view="A") if "view" in params else scene_xml()
        except Exception as exc:  # noqa: BLE001
            raise ExportError(f"scene_xml() 调用失败: {exc}") from exc
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return model, data
    raise ExportError(f"规则型运动 {sport_name} 找不到 scene_xml 模块")


def _find_scene_file(match: object) -> "Path | None":
    """Locate a ``scene`` attribute pointing at an existing XML file."""
    seen: set[int] = set()

    def scan(obj: object) -> "Path | None":
        if id(obj) in seen or isinstance(obj, (str, bytes, int, float, bool)):
            return None
        seen.add(id(obj))
        for attr in ("scene", "SCENE"):
            v = getattr(obj, attr, None)
            if isinstance(v, (str, Path)):
                pv = Path(v)
                if pv.suffix == ".xml" and pv.is_file():
                    return pv
        for v in vars(obj).values() if hasattr(obj, "__dict__") else []:
            if isinstance(v, dict):
                for x in v.values():
                    r = scan(x)
                    if r:
                        return r
            elif isinstance(v, (list, tuple)):
                for x in v:
                    r = scan(x)
                    if r:
                        return r
            elif hasattr(v, "__dict__"):
                r = scan(v)
                if r:
                    return r
        return None

    return scan(match)


def export_one(task_name: str) -> str:
    """Export one task's world pack; returns a short status string."""
    import mujoco  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    task = _task_dir(task_name)
    stage = assemble_srv(task_name, task)
    srv = stage / "srv"
    env = _parse_compose_env(task)
    # purge previously imported plugin/simulator modules between tasks —
    # any module loaded from a match stage or image root (per-task bodies
    # variants shadow each other: badminton's minimal bodies/__init__ would
    # otherwise shadow fencing's full RoboOlympics package)
    purge_roots = tuple(
        str(p).replace("\\", "/")
        for p in (
            SRV_STAGE,
            STAGE / "match_files_root",
            STAGE / "match_base_root",
            STAGE / "match_soccer_root",
            STAGE / "match_tt_g1_root",
        )
    )
    suite_names = {
        "bodies",
        "core",
        "bm",
        "bduel",
        "wc",
        "skill_api",
        "foos",
        "soccer",
        "soccer_scene",
        "fencing",
        "bout",
        "overhead",
        "opponent",
        "rl_opponent",
        "builtin_players",
        "ro_plugin",
    }
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and str(f).replace("\\", "/").startswith(purge_roots):
            sys.modules.pop(name, None)
        elif f is None and name.split(".")[0] in suite_names:
            # namespace-package residue from an earlier failed import
            sys.modules.pop(name, None)
    for p in (srv, srv / "sport" / "sim"):
        s = str(p)
        while s in sys.path:
            sys.path.remove(s)
        sys.path.insert(0, s)
    saved = {k: os.environ.get(k) for k in ("MUJOCO_GL", "PYOPENGL_PLATFORM")}
    os.environ["MUJOCO_GL"] = "disabled"
    os.environ.pop("PYOPENGL_PLATFORM", None)
    os.environ.pop("MATCH_SEED", None)
    os.environ.update(env)
    # soccer's T1 robot assets root (container /opt/sai_t1) resolves via env
    t1_assets = stage / "opt" / "sai_t1"
    if t1_assets.is_dir():
        os.environ["RCB_T1_ASSETS"] = str(t1_assets)

    sys.path.insert(0, str(ROOT / "tools"))
    import match_runtime  # noqa: PLC0415

    # engines that compose their world through mjSpec (tabletennis match,
    # soccerssl) cannot round-trip via mj_saveLastXML — record the compiled
    # spec and serialize that instead
    recorded: list[tuple[object, object]] = []
    orig_compile = mujoco.MjSpec.compile

    def _patched_compile(spec: object) -> object:
        m = orig_compile(spec)
        recorded.append((m, spec))
        return m

    # engines that compose the world as a string (tabletennis rally)
    # parse it via from_xml_string — record that argument too
    recorded_xml: list[tuple[object, str]] = []
    orig_from_string = mujoco.MjModel.from_xml_string

    def _patched_from_string(xml: str, *a: object, **kw: object) -> object:
        m = orig_from_string(xml, *a, **kw)
        recorded_xml.append((m, xml))
        return m

    recorded_path: list[tuple[object, str]] = []
    orig_from_path = mujoco.MjModel.from_xml_path

    def _patched_from_path(path: str, *a: object, **kw: object) -> object:
        m = orig_from_path(path, *a, **kw)
        recorded_path.append((m, path))
        return m

    try:
        mujoco.MjSpec.compile = _patched_compile
        mujoco.MjModel.from_xml_string = _patched_from_string
        mujoco.MjModel.from_xml_path = _patched_from_path
        try:
            match, sport_name, fmt = match_runtime.build_match(stage, env)
        finally:
            mujoco.MjSpec.compile = orig_compile
            mujoco.MjModel.from_xml_string = orig_from_string
            mujoco.MjModel.from_xml_path = orig_from_path
        try:
            model, data = _find_world(match, stage)
        except ExportError:
            # rules-only sports (fencing): the physics world is a per-seat
            # render scene built from the sport module's scene_xml()
            model, data = _scene_only_world(sport_name)
        qpos = np.asarray(data.qpos).copy()
        qvel = np.asarray(data.qvel).copy()

        # whole-world XML: the recorded spec when one matches, else the
        # engine's own serializer
        tmp = STAGE / f"match_{task_name}.xml"
        spec_xml = None
        for m_built, spec in recorded:
            if (
                getattr(m_built, "nq", None) == model.nq
                and getattr(m_built, "nv", None) == model.nv
                and getattr(m_built, "nbody", None) == model.nbody
            ):
                spec_xml = spec.to_xml()
                break
        if spec_xml is None:
            for m_built, xml_text in recorded_xml:
                if (
                    getattr(m_built, "nq", None) == model.nq
                    and getattr(m_built, "nv", None) == model.nv
                    and getattr(m_built, "nbody", None) == model.nbody
                ):
                    spec_xml = xml_text
                    break
        if spec_xml is None:
            # static-scene engines (tabletennis match): the world XML is a
            # file the engine loaded; the compiled-model serializer loses
            # data, so copy the source file (assets mirrored below as always)
            for m_built, path_text in recorded_path:
                if (
                    getattr(m_built, "nq", None) == model.nq
                    and getattr(m_built, "nv", None) == model.nv
                    and getattr(m_built, "nbody", None) == model.nbody
                    and Path(path_text).is_file()
                ):
                    spec_xml = Path(path_text).read_text(encoding="utf-8")
                    break
        if spec_xml is None:
            scene_path = _find_scene_file(match)
            if scene_path is not None:
                spec_xml = scene_path.read_text(encoding="utf-8")
        if spec_xml is not None:
            raw = spec_xml
        else:
            mujoco.mj_saveLastXML(str(tmp), model)
            if not tmp.is_file():
                raise ExportError("mj_saveLastXML 未写出文件")
            raw = tmp.read_text(encoding="utf-8")
        tmp.unlink(missing_ok=True)

        # mirror every referenced asset file into the local mirror; the
        # compiled model may reference absolute container paths or relative
        # meshdir names — both are rewritten to the task assets dir
        root = ET.fromstring(raw)
        compiler = root.find("compiler")
        refs: list[tuple[ET.Element, str]] = []
        for el in root.iter():
            v = el.get("file")
            if v:
                refs.append((el, v))
        task_assets = ASSETS / task_name
        used: set[str] = set()
        if refs:
            task_assets.mkdir(parents=True, exist_ok=True)
            for el, v in refs:
                norm = v.replace("\\", "/")
                base = norm.rsplit("/", 1)[-1]
                src_f = next(stage.glob(f"**/{base}"), None)
                if src_f is None:
                    raise ExportError(f"资产在 stage 里找不到: {v}")
                name = base
                if name in used and not (task_assets / name).is_file():
                    name = f"{src_f.parent.name}_{base}"
                used.add(name)
                dst_f = task_assets / name
                if not dst_f.is_file():
                    shutil.copy2(src_f, dst_f)
                el.set("file", name)
            if compiler is None:
                compiler = ET.SubElement(root, "compiler")
            compiler.set("meshdir", task_assets.as_posix())
        ET.indent(root, space="  ")
        xml = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(
            root, encoding="unicode"
        )

        m2 = mujoco.MjModel.from_xml_string(xml)
        if m2.nq != model.nq or m2.nv != model.nv:
            raise ExportError(
                f"回读维度不一致: nq {model.nq}->{m2.nq}, nv {model.nv}->{m2.nv}"
            )

        WORLDS.mkdir(parents=True, exist_ok=True)
        (WORLDS / f"{task_name}.xml").write_text(xml, encoding="utf-8")
        np.save(WORLDS / f"{task_name}.qpos.npy", qpos)
        np.save(WORLDS / f"{task_name}.qvel.npy", qvel)
        meta = {
            "task": task_name,
            "sport": sport_name,
            "format": fmt,
            "seed": int(env.get("RO_SEED", "0") or 0),
            "seats": env.get("RO_SEATS", ""),
            "robot_hint": env.get("RO_SPORT", ""),
            "nq": int(model.nq),
            "nv": int(model.nv),
            "nbody": int(model.nbody),
            "nmesh": int(model.nmesh),
            "note": (
                "动作/球的积分器与脚本对手为运行时层、不随静态导出；"
                "判据占位 match_verdict（Phase 2 走 efe_judge 同款桥）"
            ),
        }
        (WORLDS / f"{task_name}.meta.json").write_text(
            json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        return f"{task_name}: sport={sport_name} fmt={fmt} nq={model.nq} nmesh={model.nmesh}"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

                os.environ[k] = v


def check_assets() -> int:
    """Verify every exported world's meshes exist."""
    missing = 0
    for xml_path in sorted(WORLDS.glob("*.xml")):
        root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
        compiler = root.find("compiler")
        meshdir = (
            Path(compiler.get("meshdir"))
            if compiler is not None and compiler.get("meshdir")
            else Path(".")
        )
        asset = root.find("asset")
        for mesh in asset.findall("mesh") if asset is not None else []:
            f = mesh.get("file")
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

    if args.task:
        names = [args.task]
    elif args.all:
        names = sorted(
            p.parents[2].name[: -len("-standard")]
            for p in UPSTREAM.glob("*-standard/environment/sim/Dockerfile")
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
