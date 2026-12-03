"""Tests for the metric sandbox + family amortization (core/metric_gen.py)."""

import math

import pytest

from cloud_robotics_sim.core.metric_gen import (
    CompiledMetric,
    MetricFamily,
    MetricSafetyError,
    MetricSandbox,
    check_metric_source,
    default_progress_metric,
)


class FakeAPI:
    """Dict-backed SimStateAPI double for metric evaluation tests."""

    def __init__(self, positions: dict, fixed: set[str] | None = None) -> None:
        self.positions = positions
        self.fixed = fixed or set()
        self.contacts: set[tuple[str, str]] = set()

    def get_pos(self, name):
        return tuple(self.positions[name])

    def get_quat(self, name):
        return (1.0, 0.0, 0.0, 0.0)

    def is_fixed(self, name):
        return name in self.fixed

    def is_in_region(self, name, region):
        x, y, z = self.positions[name]
        xmin, xmax, ymin, ymax, zmin, zmax = region
        return xmin <= x <= xmax and ymin <= y <= ymax and zmin <= z <= zmax

    def distance(self, a, b):
        pa = self.positions[a] if isinstance(a, str) else a
        pb = self.positions[b] if isinstance(b, str) else b
        return math.dist(pa, pb)

    def contact(self, a, b):
        return (a, b) in self.contacts or (b, a) in self.contacts

    def above(self, a, b, margin=0.0):
        return self.positions[a][2] >= self.positions[b][2] + margin

    def upright(self, name, tolerance_deg=15.0):
        return True


GOOD_SOURCE = """
def success(api):
    return api.distance("cube", (0.7, 0.2, 0.05)) <= 0.05

def progress(api):
    dist = api.distance("cube", (0.7, 0.2, 0.05))
    if dist <= 0.05:
        return 1.0
    return max(0.0, 1.0 - dist / 0.4)
"""


class TestSandbox:
    """Metric sandbox safety and evaluation."""

    def test_compile_and_evaluate(self):
        metric = MetricSandbox().compile(GOOD_SOURCE)
        api = FakeAPI({"cube": (0.7, 0.2, 0.05)})
        assert metric.success(api) is True
        assert metric.progress(api) == 1.0

    def test_progress_clamped(self):
        metric = MetricSandbox().compile(GOOD_SOURCE)
        far = FakeAPI({"cube": (10.0, 10.0, 10.0)})
        assert metric.progress(far) == 0.0
        near = FakeAPI({"cube": (0.9, 0.2, 0.05)})
        assert 0.0 < metric.progress(near) < 1.0

    def test_math_allowed(self):
        source = (
            "def success(api):\n"
            "    return math.sqrt(4.0) == 2.0\n"
            "def progress(api):\n"
            "    return math.pi / 10.0\n"
        )
        metric = MetricSandbox().compile(source)
        assert metric.success(FakeAPI({})) is True

    def test_missing_functions_rejected(self):
        with pytest.raises(MetricSafetyError, match="must define"):
            check_metric_source("def success(api):\n    return True\n")

    def test_syntax_error_wrapped(self):
        with pytest.raises(MetricSafetyError, match="not valid Python"):
            check_metric_source("def success(api)\n")

    @pytest.mark.parametrize(
        "source,fragment",
        [
            (
                "import os\ndef success(api):\n    return True\n"
                "def progress(api):\n    return 0.0\n",
                "disallowed syntax",
            ),
            (
                "def success(api):\n    return open('x')\n"
                "def progress(api):\n    return 0.0\n",
                "disallowed call",
            ),
            (
                "def success(api):\n    return api.hack()\n"
                "def progress(api):\n    return 0.0\n",
                "unknown api method",
            ),
            (
                "def success(api):\n    return api.__class__\n"
                "def progress(api):\n    return 0.0\n",
                "dunder",
            ),
            (
                "def success(api):\n    x = (y := 1)\n    return True\n"
                "def progress(api):\n    return 0.0\n",
                "disallowed syntax",
            ),
            (
                "def success(api):\n    return os.system('ls')\n"
                "def progress(api):\n    return 0.0\n",
                "disallowed call",
            ),
        ],
    )
    def test_safety_violations_rejected(self, source: str, fragment: str):
        with pytest.raises(MetricSafetyError, match=fragment):
            check_metric_source(source)

    def test_runtime_error_propagates(self):
        source = (
            "def success(api):\n"
            "    return api.distance('ghost', (0, 0, 0)) < 1.0\n"
            "def progress(api):\n"
            "    return 0.0\n"
        )
        metric = MetricSandbox().compile(source)
        with pytest.raises(KeyError):
            metric.success(FakeAPI({}))

    def test_serialization(self):
        metric = MetricSandbox().compile(GOOD_SOURCE)
        data = metric.to_dict()
        assert data["version"] == 1
        assert data["digest"] in data["source_sha256"] or len(data["digest"]) == 16
        assert "def success" not in str(data)


class TestDefaultProgress:
    """Default progress metric fallback."""

    def test_distance_threshold_default(self):
        metric = default_progress_metric(
            {
                "type": "distance_threshold",
                "params": {
                    "object": "cube",
                    "target_position": [0.7, 0.2, 0.05],
                    "threshold": 0.05,
                },
            }
        )
        assert isinstance(metric, CompiledMetric)
        at_goal = FakeAPI({"cube": (0.7, 0.2, 0.05)})
        assert metric.success(at_goal) is True
        assert metric.progress(at_goal) == 1.0
        halfway = FakeAPI({"cube": (0.7 + 0.1, 0.2, 0.05)})
        assert 0.4 < metric.progress(halfway) < 0.6

    def test_unknown_type_falls_back_to_step(self):
        metric = default_progress_metric(
            {"type": "pose_window", "params": {"object": "cube"}}
        )
        assert metric.progress(FakeAPI({})) == 0.0


class TestMetricFamily:
    """MetricFamily amortization binding."""

    def test_bind_and_report(self):
        metric = MetricSandbox().compile(GOOD_SOURCE)
        family = MetricFamily(family_id="retrieve_cube", metric=metric, reviewed=True)
        family.bind("retrieve_cube", "retrieve_cube")
        family.bind("retrieve_cube_pivot1", "retrieve_cube")
        report = family.coverage_report()
        assert report["member_count"] == 2
        assert report["reviewed"] is True
        assert report["members"] == ["retrieve_cube", "retrieve_cube_pivot1"]

    def test_cross_family_rejected(self):
        family = MetricFamily(
            family_id="retrieve_cube", metric=MetricSandbox().compile(GOOD_SOURCE)
        )
        with pytest.raises(Exception, match="never cross families"):
            family.bind("other_task", "other_family")
