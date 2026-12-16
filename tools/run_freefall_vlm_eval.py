#!/usr/bin/env python
"""freefall_genesis VLM 评测 harness：agent 闭环直驱 + EFE 同判据裁决。

与标准 runner（configs/tasks/efe/freefall/）共享同一判据函数
``freefall_pick_place_verdict``（判据抽样对齐：两条路径一个事实源）。
场景程序化复刻编译配置：efe_tabletop 式桌面 + cup/tray + franka_panda。

用法（真实 VLM，key 经环境变量注入）：
    DEEPSEEK_API_KEY=... python tools/run_freefall_vlm_eval.py --provider deepseek
    DASHSCOPE_API_KEY=... python tools/run_freefall_vlm_eval.py --provider qwen

离线演示（假 provider 脚本，零网络）：
    python tools/run_freefall_vlm_eval.py --provider fake

仅规划不驱动机械臂是默认；--live 经 GenesisArmSink 下发（顶抓原语）。
Linux/K8s 上运行（真实渲染需要 GL context；Windows 见 AGENTS.md 1.5.1
pyglet 说明）。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "plugins" / "agents" / "freefall_genesis" / "core"))

FRANKA_ARM_DOFS = (0, 1, 2, 3, 4, 5, 6)
FRANKA_GRIPPER_DOFS = (7, 8)
GRASP_LINK_HINTS = (
    "panda_hand",
    "panda_link8",
    "panda_link7",
    "ee_link",
    "wrist_3_link",
)


def build_scene(task_text: str):
    import genesis as gs

    gs.init(backend=gs.cpu, precision="32", logging_level="warning")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.01, substeps=1),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane())
    # 布局以臂展为约束：franka  reach ≈ 0.855m，基地(0,0.1) 到 物体(±0.2,0.55)
    # 水平距离 ≈ 0.54m，可达。
    cup = scene.add_entity(
        gs.morphs.Box(size=(0.05, 0.05, 0.05), pos=(-0.2, 0.55, 0.025)),
        surface=gs.surfaces.Plastic(color=(0.85, 0.2, 0.2)),
    )
    tray = scene.add_entity(
        gs.morphs.Box(size=(0.2, 0.2, 0.02), pos=(0.2, 0.55, 0.01), fixed=True),
        surface=gs.surfaces.Plastic(color=(0.2, 0.35, 0.85)),
    )
    from cloud_robotics_sim.core.embodiment import EmbodimentConfig, FrankaPanda

    robot = FrankaPanda(
        EmbodimentConfig(name="franka_panda", base_position=(0.0, 0.1, 0.0))
    )
    robot.spawn(scene)
    franka = robot.entity
    cam = scene.add_camera(
        res=(640, 360),
        pos=(0.0, -0.4, 1.2),
        lookat=(0.0, 0.55, 0.0),
    )
    scene.build(n_envs=1)
    reset = getattr(robot, "reset", None)
    if callable(reset):
        reset()  # 应用延迟的 PD gains（FrankaPanda spawn 期实体未建，增益在首次 reset 下发）
    for _ in range(30):  # 沉降稳定
        scene.step()
    franka = (
        robot.entity.gs_entity if hasattr(robot.entity, "gs_entity") else robot.entity
    )
    return scene, cup, tray, franka, cam


def make_provider(name: str, model: str | None):
    from freefall_genesis.vendor.providers.fake import FakeProvider

    if name == "fake":
        script = (
            'say "I see the scene"\n'
            "inspect cup\n"
            'note "cup is left of the tray"\n'
            "pick cup\n"
            "place cup tray\n"
            'done "cup placed (scripted)"\n'
        )
        return FakeProvider(script=script, chunk=5)
    from freefall_genesis.openai_compatible import OpenAICompatibleProvider

    if name == "deepseek":
        return OpenAICompatibleProvider.deepseek_flash()
    if name == "qwen":
        m = model or "qwen-vl-max"
        return OpenAICompatibleProvider.from_vendor("dashscope", m)
    if name == "kimi":
        m = model or "moonshot-v1-8k-vision-preview"
        return OpenAICompatibleProvider.from_vendor("moonshot", m)
    raise SystemExit(f"unknown provider: {name}")


def make_sink(live: bool, franka, cup, tray, scene):
    from freefall_genesis.actuate import DryRunSink

    if not live:
        return DryRunSink(echo=lambda line: print(line, flush=True))
    import numpy as np

    from freefall_genesis.arm import GenesisArmSink

    lo, hi = franka.get_dofs_limit()
    grasp_link = None
    for hint in GRASP_LINK_HINTS:
        try:
            grasp_link = franka.get_link(hint)
            break
        except Exception:
            continue
    if grasp_link is None:
        raise SystemExit("no grasp link found on franka")

    def object_pos(name: str):
        ent = {"cup": cup, "tray": tray}.get(name)
        if ent is None:
            return None
        return np.asarray(ent.get_pos(), dtype=float).reshape(3)

    def object_teleport(name: str, pos) -> None:
        ent = {"cup": cup, "tray": tray}.get(name)
        if ent is None:
            return
        ent.set_pos(np.asarray(pos, dtype=float))

    return GenesisArmSink(
        arm=franka,
        arm_dofs=FRANKA_ARM_DOFS,
        gripper_dofs=FRANKA_GRIPPER_DOFS,
        grasp_link=grasp_link,
        joint_limits=np.stack([np.asarray(lo), np.asarray(hi)], axis=1),
        gripper_limits=(0.0, 0.04),
        stepper=scene,
        ticks_per_control=10,
        converge_tol=0.01,
        max_ticks=300,
        object_pos=object_pos,
        object_teleport=object_teleport,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--provider", default="fake", choices=["fake", "deepseek", "qwen", "kimi"]
    )
    ap.add_argument("--model", default=None)
    ap.add_argument("--task", default="put the cup on the tray")
    ap.add_argument("--live", action="store_true", help="经 GenesisArmSink 真实下发")
    ap.add_argument("--runs-dir", default=None, help="遥测 JSONL 目录")
    ap.add_argument("--settle-steps", type=int, default=60)
    args = ap.parse_args()

    from cloud_robotics_sim.runtime.efe import _aabb_of, freefall_pick_place_verdict
    from freefall_genesis.gate import SafetyGate
    from freefall_genesis.host import EpisodeHost, objects_from_names
    from freefall_genesis.observe import GenesisFrameSource

    scene, cup, tray, franka, cam = build_scene(args.task)
    objects = objects_from_names(["cup", "tray"], receptacles={"tray"})
    frames = GenesisFrameSource(
        cam, object_aabb=lambda name: _aabb_of({"cup": cup, "tray": tray}[name])
    )
    sink = make_sink(args.live, franka, cup, tray, scene)
    host = EpisodeHost(
        frames=frames,
        sink=sink,
        gate=SafetyGate(objects=objects, autonomous=True),
        runs_dir=args.runs_dir,
    )
    provider = make_provider(args.provider, args.model)

    result = asyncio.run(host.episode(args.task, provider))
    for _ in range(args.settle_steps):
        scene.step()
    verdict = freefall_pick_place_verdict(cup, tray)
    cup_lo, cup_hi = _aabb_of(cup)
    tray_lo, tray_hi = _aabb_of(tray)
    report = {
        "verdict": bool(verdict),
        "agent_done": result.done,
        "summary": result.summary,
        "error": result.error,
        "turns": result.turns,
        "steps": len(result.steps),
        "executed": [s.command.verb for s in result.steps if s.executed],
        "telemetry": result.telemetry_path,
        "debug": {
            "cup_aabb": [np.round(cup_lo, 3).tolist(), np.round(cup_hi, 3).tolist()],
            "tray_aabb": [np.round(tray_lo, 3).tolist(), np.round(tray_hi, 3).tolist()],
        },
    }
    print(json.dumps(report, ensure_ascii=False))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if verdict else 1)  # 跳过 1.5.1 Windows 退出期 pyglet 析构；Linux 无害


if __name__ == "__main__":
    raise SystemExit(main())
