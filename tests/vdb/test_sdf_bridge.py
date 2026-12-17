"""GPU 常驻 Quadrants SDF 采样与接触桥测试（xuvdb 缺失时优雅 skip）。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.optional_deps import xuvdb_only

pytestmark = xuvdb_only

import trimesh  # noqa: E402

from cloud_robotics_sim.utils.genesis_compat import (  # noqa: E402
    ensure_genesis_initialized,
)
from cloud_robotics_sim.vdb.core.vdb_xuvdb import XuvdbVolume  # noqa: E402
from cloud_robotics_sim.vdb.rope_xpbd import XpbdRope, XuvdbSdfField  # noqa: E402
from cloud_robotics_sim.vdb.sdf_bridge import SdfContactBridge  # noqa: E402


def _init() -> None:
    ensure_genesis_initialized(use_cuda=False, seed=0)


def _two_sphere_grid():
    import xuvdb

    grid = xuvdb.VdbGrid(
        background=0.03,
        voxel_size=0.01,
        origin_world=(0.1, -0.2, 0.05),
        leaf_log2=4,
        grid_class="level set",
    )
    grid.stamp_sphere((0.15, -0.1, 0.15), radius=0.1, band=3.0)
    grid.stamp_sphere((0.25, -0.05, 0.12), radius=0.05, band=3.0)
    return grid


def _floor_grid(voxel_size: float = 0.005, band: float = 12.0):
    import xuvdb

    floor = trimesh.creation.box(extents=(4.0, 4.0, 0.1))
    floor.apply_translation((0.0, 0.0, -0.05))
    return xuvdb.mesh_to_level_set(
        np.asarray(floor.vertices, np.float32),
        np.asarray(floor.faces),
        voxel_size=voxel_size,
        band=band,
    )


def test_sample_matches_gpu_volume_torch_and_numpy() -> None:
    """融合采样在 extend=0/1 下与 GpuVolume 距离、法向、有效位一致。"""
    _init()
    import xuvdb

    grid = _two_sphere_grid()
    vol = xuvdb.GpuVolume(grid)
    bridge = SdfContactBridge(XuvdbVolume(grid=grid))
    pts = np.random.default_rng(42).uniform(-0.1, 0.4, (1024, 3)).astype(np.float32)

    for extend in (0, 1):
        d_ref = vol.sample(pts, linear=True)
        n_ref, v_ref = vol.sdf_normal(pts, extend=extend, return_valid=True)
        d_np, n_np, v_np = bridge.sample(pts, extend=extend)
        np.testing.assert_allclose(d_np, d_ref, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(n_np, n_ref, rtol=1e-4, atol=1e-5)
        np.testing.assert_array_equal(v_np, v_ref)

        pts_t = torch.from_numpy(pts)
        d_t, n_t, v_t = bridge.sample(pts_t, extend=extend)
        assert d_t.device == n_t.device == v_t.device
        assert d_t.dtype == torch.float32
        torch.testing.assert_close(
            d_t.cpu(), torch.from_numpy(d_ref), rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(
            n_t.cpu(), torch.from_numpy(n_ref), rtol=1e-4, atol=1e-5
        )
        assert torch.equal(v_t.cpu(), torch.from_numpy(v_ref))

    # Near-surface point is in-band (valid=1); deep interior (|d| > band) has
    # valid=0 in both GpuVolume and the bridge.
    d_single, n_single, v_single = bridge.sample(
        np.array([0.15, -0.1, 0.24], np.float32)
    )
    assert d_single == pytest.approx(-0.01, abs=1e-6)
    assert n_single.shape == (3,) and v_single == 1
    _, _, v_center = bridge.sample(np.array([0.15, -0.1, 0.15], np.float32))
    assert v_center == 0


def test_out_of_range_leaf_coordinates_do_not_alias() -> None:
    """超出 ±2^19 叶坐标域的点回退 background，不与原点叶混叠。"""
    _init()
    bridge = SdfContactBridge(_two_sphere_grid())
    far = np.array(
        [
            [1e9, 0.15, 0.15],
            [0.15, -1e9, 0.15],
            [0.15, -0.1, -1e9],
            [0.15, -0.1, 0.24],
        ],
        dtype=np.float32,
    )
    d, n, v = bridge.sample(far)
    np.testing.assert_allclose(d[:3], 0.03, atol=1e-7)
    np.testing.assert_array_equal(v[:3], 0)
    np.testing.assert_allclose(n[:3], 0.0, atol=1e-7)
    assert d[3] == pytest.approx(-0.01, abs=1e-6) and v[3] == 1


def test_query_contacts_penetration_margin_and_surface_point() -> None:
    """球体代理穿透深度、margin 激活、表面投影点与带外零法向。"""
    _init()
    bridge = SdfContactBridge(_two_sphere_grid())
    centers = torch.tensor(
        [
            [0.15, -0.1, 0.26],  # d = 0.01 < r = 0.02 -> pen = +0.01
            [
                0.15,
                -0.1,
                0.273,
            ],  # d = 0.023, r + margin = 0.025 -> active, pen = -0.003
            [
                0.15,
                -0.1,
                0.29,
            ],  # d = 0.04 > band -> background 0.03 > r + margin -> inactive
            [2.0, 2.0, 2.0],  # far outside band -> inactive, zero normal
        ],
        dtype=torch.float32,
    )
    res = bridge.query_contacts(centers, 0.02, margin=0.005)
    assert res.active.tolist() == [1, 1, 0, 0]
    assert res.penetration[0].item() == pytest.approx(0.01, abs=1e-5)
    assert res.penetration[1].item() == pytest.approx(-0.003, abs=1e-5)
    torch.testing.assert_close(
        res.normal[0],
        torch.tensor([0.0, 0.0, 1.0], device=res.normal.device),
        atol=1e-4,
        rtol=1e-4,
    )
    # Projected surface point lies on the zero level set.
    d_surf, _, _ = bridge.sample(res.point[:2])
    torch.testing.assert_close(
        d_surf, torch.zeros(2, device=d_surf.device), atol=2e-4, rtol=1e-4
    )
    assert torch.all(res.normal[3] == 0.0)


def test_as_sdf_field_matches_legacy_and_drives_xpbd_rope() -> None:
    """SdfField 适配器与 XuvdbSdfField 数值一致，并可直接驱动 XpbdRope。"""
    _init()
    grid = _two_sphere_grid()
    xvol = XuvdbVolume(grid=grid)
    bridge = SdfContactBridge(xvol)
    legacy = XuvdbSdfField(xvol, normal_extend=1)
    device_field = bridge.as_sdf_field(normal_extend=1)
    rope = XpbdRope(
        6,
        0.02,
        origin=(0.15, -0.1, 0.30),
        direction=(1.0, 0.0, 0.0),
        substeps=2,
        solver_iterations=2,
    )
    pts = torch.tensor(
        [[0.15, -0.1, 0.26], [0.25, -0.05, 0.18]],
        dtype=torch.float32,
        device=rope.device,
    )
    d_ref, n_ref = legacy.sample(pts)
    d_got, n_got = device_field.sample(pts)
    torch.testing.assert_close(d_got.cpu(), d_ref.cpu(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(n_got.cpu(), n_ref.cpu(), rtol=1e-4, atol=1e-5)
    for _ in range(5):
        rope.step(1.0 / 60.0, field=device_field)
    pos = rope.positions
    assert pos.shape == (6, 3)
    assert torch.isfinite(pos).all()


def test_compute_entity_wrenches_rotates_offset_and_torque() -> None:
    """旋转 90° 的 link 上偏置球代理的世界力臂与 r×F 力矩正确。"""
    _init()
    import genesis as gs

    bridge = SdfContactBridge(_floor_grid())
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 120.0),
        rigid_options=gs.options.RigidOptions(
            enable_collision=False, gravity=(0, 0, 0)
        ),
        show_viewer=False,
    )
    quat = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])
    link = scene.add_entity(
        gs.morphs.Box(size=(0.04, 0.04, 0.04), pos=(0.0, 0.0, 0.08), quat=quat),
        material=gs.materials.Rigid(),
    )
    scene.build(n_envs=1)
    # Local +Z offset rotates to world +X under +90° yaw.
    spheres = [(0, (0.0, 0.0, 0.05), 0.05)]
    force, torque = bridge.compute_entity_wrenches(
        link, spheres, stiffness=1000.0, damping=0.0
    )
    assert force.shape == (1, 1, 3) and torque.shape == (1, 1, 3)
    # Sphere center at (0.05, 0, 0.08), floor distance 0.08 > r -> inactive.
    assert float(force.abs().sum()) == 0.0

    link.set_pos(np.array([[0.0, 0.0, 0.03]]), zero_velocity=True)
    force, torque = bridge.compute_entity_wrenches(
        link, spheres, stiffness=1000.0, damping=0.0
    )
    # Sphere center z = 0.03 -> pen = 0.02 -> F = (0, 0, 20); arm = (0.05, 0, 0).
    assert force[0, 0, 2].item() == pytest.approx(20.0, rel=1e-3)
    assert torque[0, 0, 1].item() == pytest.approx(-1.0, rel=1e-3)
    assert abs(torque[0, 0, 0].item()) < 1e-5 and abs(torque[0, 0, 2].item()) < 1e-5


def test_genesis_batched_rigid_sphere_settles_on_xuvdb_floor() -> None:
    """批量 Genesis 刚体仅经 Quadrants SDF 接触桥与地面碰撞并稳定沉降。"""
    _init()
    import genesis as gs

    bridge = SdfContactBridge(_floor_grid())
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 120.0, substeps=1),
        rigid_options=gs.options.RigidOptions(
            enable_collision=False, gravity=(0, 0, -9.81)
        ),
        show_viewer=False,
    )
    ball = scene.add_entity(
        gs.morphs.Sphere(radius=0.05, pos=(0.0, 0.0, 0.15)),
        material=gs.materials.Rigid(friction=0.5),
    )
    scene.build(n_envs=2)
    spheres = [(0, (0.0, 0.0, 0.0), 0.05)]
    for _ in range(240):
        assert bridge.apply_to_entity(
            ball, spheres, stiffness=4000.0, damping=40.0, friction=0.5
        )
        scene.step()
    z = ball.get_pos().reshape(-1, 3)[:, 2]
    vz = ball.get_vel().reshape(-1, 6)[:, 2]
    assert torch.all((z > 0.035) & (z < 0.065))
    assert torch.all(vz.abs() < 0.05)
