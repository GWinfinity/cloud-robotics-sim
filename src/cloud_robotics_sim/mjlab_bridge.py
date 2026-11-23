"""Windows ctypes bridge registering AutoBio's ``mjlab`` MuJoCo plugins.

AutoBio ships ``libmjlab.so.3.3.0`` (Linux ELF, no source): an SDF plugin
(``mjlab.sdf.thread`` — helical screw threads as signed-distance fields)
and a passive plugin (``mjlab.passive.detent`` — instrument-lid detents).
MuJoCo's Python bindings expose no plugin registration API, but
``mjp_registerPlugin`` is exported from ``mujoco.dll``, so this module
builds the ``mjpPlugin`` struct (see ``mujoco/include/mujoco/mjplugin.h``)
with ctypes and registers both plugins before any model compile.

Physics fidelity (Phase 1 scope): the thread SDF is a helix-tube
approximation good enough for mesh generation and visualisation; the
detent passive force is a no-op (frozen-state exports and nop gates do
not step physics). Phase 2's judge bridge needs the real force profiles
and should revisit both callbacks.

Byte-exact ``model_sha`` is NOT pursued: platform-level differences in
``mj_saveModel`` output (Windows vs the Linux image's MuJoCo 3.3.0)
already break the hash for scenes with zero plugin elements
(``insert_centrifuge_5430``), so structural fidelity + deterministic
seeded reset is the contract instead (recorded in each meta).
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path

_REGISTERED = False

#: mjtNum is double in MuJoCo 3.3.
_mjtnum = ctypes.c_double

# ---------------------------------------------------------------------------
# callback types (mjplugin.h)
# ---------------------------------------------------------------------------
_mjf_nstate = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
_mjf_nsensordata = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
)
_mjf_init = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
)
_mjf_destroy = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int)
_mjf_copy = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
)
_mjf_reset = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.POINTER(_mjtnum), ctypes.c_void_p, ctypes.c_int
)
_mjf_compute = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
)
_mjf_advance = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
_mjf_visualize = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
)
_mjf_actuator_act_dot = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
)
_mjf_sdf_distance = ctypes.CFUNCTYPE(
    _mjtnum, ctypes.POINTER(_mjtnum), ctypes.c_void_p, ctypes.c_int
)
_mjf_sdf_gradient = ctypes.CFUNCTYPE(
    None,
    ctypes.POINTER(_mjtnum),
    ctypes.POINTER(_mjtnum),
    ctypes.c_void_p,
    ctypes.c_int,
)
_mjf_sdf_staticdistance = ctypes.CFUNCTYPE(
    _mjtnum, ctypes.POINTER(_mjtnum), ctypes.POINTER(_mjtnum)
)
_mjf_sdf_attribute = ctypes.CFUNCTYPE(
    None,
    ctypes.POINTER(_mjtnum),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_char_p),
)
_mjf_sdf_aabb = ctypes.CFUNCTYPE(None, ctypes.POINTER(_mjtnum), ctypes.POINTER(_mjtnum))


class MjpPlugin(ctypes.Structure):
    """Mirror of ``struct mjpPlugin`` (mjplugin.h, MuJoCo 3.3)."""

    _fields_ = [
        ("name", ctypes.c_char_p),
        ("nattribute", ctypes.c_int),
        ("attributes", ctypes.POINTER(ctypes.c_char_p)),
        ("capabilityflags", ctypes.c_int),
        ("needstage", ctypes.c_int),
        ("nstate", _mjf_nstate),
        ("nsensordata", _mjf_nsensordata),
        ("init", _mjf_init),
        ("destroy", _mjf_destroy),
        ("copy", _mjf_copy),
        ("reset", _mjf_reset),
        ("compute", _mjf_compute),
        ("advance", _mjf_advance),
        ("visualize", _mjf_visualize),
        ("actuator_act_dot", _mjf_actuator_act_dot),
        ("sdf_distance", _mjf_sdf_distance),
        ("sdf_gradient", _mjf_sdf_gradient),
        ("sdf_staticdistance", _mjf_sdf_staticdistance),
        ("sdf_attribute", _mjf_sdf_attribute),
        ("sdf_aabb", _mjf_sdf_aabb),
    ]


#: Keep every callback and string array alive for the process lifetime.
_KEEPALIVE: list = []

mjPLUGIN_PASSIVE = 1 << 2  # noqa: N816 (mirrors MuJoCo)
mjPLUGIN_SDF = 1 << 3  # noqa: N816 (mirrors MuJoCo)

#: Instance-slot configs captured per compiled model by document order of
#: <plugin> instance elements (the exporter and judge bridge both parse
#: the same XMLs, so slot order is deterministic).
SLOT_CONFIGS: list[dict[str, float]] = []


# ---------------------------------------------------------------------------
# thread SDF: helical ridge around a cylinder.
#   pitch: axial advance per turn; radius: cylinder radius;
#   low/high: axial extent; gauge: ridge (tube) radius.
# ---------------------------------------------------------------------------
def _thread_distance(x: float, y: float, z: float, cfg: dict[str, float]) -> float:
    pitch = cfg.get("pitch", 0.003) or 0.003
    radius = cfg.get("radius", 0.006) or 0.006
    gauge = cfg.get("gauge", 0.0009) or 0.0009
    rho = math.hypot(x, y)
    theta = 2.0 * math.pi * z / pitch
    phi = math.atan2(y, x)
    delta = math.atan2(math.sin(phi - theta), math.cos(phi - theta))
    # distance to the helix centre-line at the same axial coordinate
    d_helix = math.hypot(rho - radius, rho * delta)
    return d_helix - gauge


def _thread_aabb(cfg: dict[str, float]) -> list[float]:
    # low/high in the XML are upstream-internal normalisations, not metres;
    # a few pitches of thread around the origin keeps marching cubes finite
    # (Phase 2 should recover the exact extent from the reference build).
    pitch = cfg.get("pitch", 0.003) or 0.003
    radius = cfg.get("radius", 0.006) or 0.006
    gauge = cfg.get("gauge", 0.0009) or 0.0009
    r = radius + 2.0 * gauge
    z = 4.0 * pitch
    return [-r, -r, -z, r, r, z]


def _cfg_for(instance: int) -> dict[str, float]:
    if 0 <= instance < len(SLOT_CONFIGS):
        return SLOT_CONFIGS[instance]
    return {}


def _register_thread(register) -> None:
    attrs = (ctypes.c_char_p * 5)(b"pitch", b"radius", b"low", b"high", b"gauge")
    attr_ptr = ctypes.cast(attrs, ctypes.POINTER(ctypes.c_char_p))

    @_mjf_nstate
    def nstate(m, instance):
        return 0

    @_mjf_nsensordata
    def nsensordata(m, instance, sensor_id):
        return 0

    @_mjf_init
    def init(m, d, instance):
        return 0

    @_mjf_reset
    def reset(m, plugin_state, plugin_data, instance):
        return None

    @_mjf_compute
    def compute(m, d, instance, capability_bit):
        return None

    @_mjf_sdf_distance
    def sdf_distance(point, d, instance):
        cfg = _cfg_for(instance)
        return _mjtnum(_thread_distance(point[0], point[1], point[2], cfg)).value

    @_mjf_sdf_gradient
    def sdf_gradient(grad, point, d, instance):
        cfg = _cfg_for(instance)
        eps = 1e-6
        x, y, z = point[0], point[1], point[2]
        grad[0] = (
            _thread_distance(x + eps, y, z, cfg) - _thread_distance(x - eps, y, z, cfg)
        ) / (2 * eps)
        grad[1] = (
            _thread_distance(x, y + eps, z, cfg) - _thread_distance(x, y - eps, z, cfg)
        ) / (2 * eps)
        grad[2] = (
            _thread_distance(x, y, z + eps, cfg) - _thread_distance(x, y, z - eps, cfg)
        ) / (2 * eps)
        n = math.sqrt(grad[0] ** 2 + grad[1] ** 2 + grad[2] ** 2)
        if n > 1e-12:
            grad[0] /= n
            grad[1] /= n
            grad[2] /= n

    @_mjf_sdf_staticdistance
    def sdf_staticdistance(point, attributes):
        cfg = {
            "pitch": attributes[0],
            "radius": attributes[1],
            "low": attributes[2],
            "high": attributes[3],
            "gauge": attributes[4],
        }
        return _mjtnum(_thread_distance(point[0], point[1], point[2], cfg)).value

    @_mjf_sdf_attribute
    def sdf_attribute(attribute, name, value):
        return None

    @_mjf_sdf_aabb
    def sdf_aabb(aabb, attributes):
        cfg = {
            "pitch": attributes[0],
            "radius": attributes[1],
            "low": attributes[2],
            "high": attributes[3],
            "gauge": attributes[4],
        }
        for i, v in enumerate(_thread_aabb(cfg)):
            aabb[i] = v

    plugin = MjpPlugin()
    plugin.name = b"mjlab.sdf.thread"
    plugin.nattribute = 5
    plugin.attributes = attr_ptr
    plugin.capabilityflags = mjPLUGIN_SDF
    plugin.needstage = 0
    plugin.nstate = nstate
    plugin.nsensordata = nsensordata
    plugin.init = init
    plugin.destroy = ctypes.cast(ctypes.c_void_p(None), _mjf_destroy)
    plugin.copy = ctypes.cast(ctypes.c_void_p(None), _mjf_copy)
    plugin.reset = reset
    plugin.compute = compute
    plugin.advance = ctypes.cast(ctypes.c_void_p(None), _mjf_advance)
    plugin.visualize = ctypes.cast(ctypes.c_void_p(None), _mjf_visualize)
    plugin.actuator_act_dot = ctypes.cast(ctypes.c_void_p(None), _mjf_actuator_act_dot)
    plugin.sdf_distance = sdf_distance
    plugin.sdf_gradient = sdf_gradient
    plugin.sdf_staticdistance = sdf_staticdistance
    plugin.sdf_attribute = sdf_attribute
    plugin.sdf_aabb = sdf_aabb
    _KEEPALIVE.extend([attrs, plugin, locals()])
    register(ctypes.byref(plugin))


def _register_detent(register) -> None:
    @_mjf_nstate
    def nstate(m, instance):
        return 0

    @_mjf_nsensordata
    def nsensordata(m, instance, sensor_id):
        return 0

    @_mjf_init
    def init(m, d, instance):
        return 0

    @_mjf_reset
    def reset(m, plugin_state, plugin_data, instance):
        return None

    @_mjf_compute
    def compute(m, d, instance, capability_bit):
        # Phase 1: no force profile (nop gates never step physics).  Phase 2
        # should port the detent torque curve here.
        return None

    plugin = MjpPlugin()
    plugin.name = b"mjlab.passive.detent"
    plugin.nattribute = 0
    plugin.attributes = None
    plugin.capabilityflags = mjPLUGIN_PASSIVE
    plugin.needstage = 0
    plugin.nstate = nstate
    plugin.nsensordata = nsensordata
    plugin.init = init
    plugin.destroy = ctypes.cast(ctypes.c_void_p(None), _mjf_destroy)
    plugin.copy = ctypes.cast(ctypes.c_void_p(None), _mjf_copy)
    plugin.reset = reset
    plugin.compute = compute
    plugin.advance = ctypes.cast(ctypes.c_void_p(None), _mjf_advance)
    plugin.visualize = ctypes.cast(ctypes.c_void_p(None), _mjf_visualize)
    plugin.actuator_act_dot = ctypes.cast(ctypes.c_void_p(None), _mjf_actuator_act_dot)
    plugin.sdf_distance = ctypes.cast(ctypes.c_void_p(None), _mjf_sdf_distance)
    plugin.sdf_gradient = ctypes.cast(ctypes.c_void_p(None), _mjf_sdf_gradient)
    plugin.sdf_staticdistance = ctypes.cast(
        ctypes.c_void_p(None), _mjf_sdf_staticdistance
    )
    plugin.sdf_attribute = ctypes.cast(ctypes.c_void_p(None), _mjf_sdf_attribute)
    plugin.sdf_aabb = ctypes.cast(ctypes.c_void_p(None), _mjf_sdf_aabb)
    _KEEPALIVE.append(plugin)
    register(ctypes.byref(plugin))


def register() -> None:
    """Register both mjlab plugins against the loaded mujoco DLL (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    import mujoco

    dll_path = Path(mujoco.__file__).resolve().parent / (
        "mujoco.dll" if os.name == "nt" else "libmujoco.so"
    )
    dll = ctypes.CDLL(str(dll_path))
    register_fn = dll.mjp_registerPlugin
    register_fn.argtypes = [ctypes.POINTER(MjpPlugin)]
    register_fn.restype = ctypes.c_int
    _register_thread(register_fn)
    _register_detent(register_fn)
    _REGISTERED = True


def load_slot_configs(xml_path: str | Path) -> None:
    """Capture <plugin> instance configs in document order for SDF lookups.

    ``sdf_distance`` receives only the instance slot at runtime; the XML
    document order of ``<instance>`` elements under ``<extension><plugin>``
    is the slot order MuJoCo assigns, so we mirror it here.
    """
    import xml.etree.ElementTree as ET

    SLOT_CONFIGS.clear()
    root = ET.parse(xml_path).getroot()
    for plugin_el in root.iter("plugin"):
        for inst in plugin_el.findall("instance"):
            cfg = {}
            for config in inst.findall("config"):
                key = config.get("key")
                value = config.get("value")
                if key is not None and value is not None:
                    try:
                        cfg[key] = float(value)
                    except ValueError:
                        pass
            SLOT_CONFIGS.append(cfg)
