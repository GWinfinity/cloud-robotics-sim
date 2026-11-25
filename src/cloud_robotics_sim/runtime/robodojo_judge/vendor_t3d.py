"""Minimal ``transforms3d.quaternions`` replacement (wxyz order, numpy only).

The vendored RoboDojo judge modules use exactly five helpers from
``transforms3d`` (``quat2mat``/``mat2quat``/``qmult``/``qinverse``/``qnorm``);
the project does not depend on transforms3d, so this shim re-implements those
five with identical wxyz conventions on top of numpy/scipy (both project
dependencies). Semantics cross-checked against transforms3d 0.6.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def quat2mat(q: np.ndarray) -> np.ndarray:
    """Wxyz quaternion -> 3x3 rotation matrix."""
    w, x, y, z = np.asarray(q, dtype=float).reshape(4)
    mat: np.ndarray = Rotation.from_quat([x, y, z, w]).as_matrix()
    return mat


def mat2quat(m: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> wxyz quaternion."""
    quat: np.ndarray = Rotation.from_matrix(
        np.asarray(m, dtype=float).reshape(3, 3)
    ).as_quat()
    x, y, z, w = (float(v) for v in quat)
    result: np.ndarray = np.array([w, x, y, z], dtype=float)
    return result


def qnorm(q: np.ndarray) -> float:
    """Quaternion norm."""
    return float(np.linalg.norm(np.asarray(q, dtype=float).reshape(4)))


def qinverse(q: np.ndarray) -> np.ndarray:
    """Quaternion inverse (conjugate / squared norm)."""
    w, x, y, z = (float(v) for v in np.asarray(q, dtype=float).reshape(4))
    n2 = w * w + x * x + y * y + z * z
    result: np.ndarray = np.array([w, -x, -y, -z], dtype=float) / n2
    return result


def qmult(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz quaternions."""
    w1, x1, y1, z1 = np.asarray(q1, dtype=float).reshape(4)
    w2, x2, y2, z2 = np.asarray(q2, dtype=float).reshape(4)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


class _Quaternions:
    quat2mat = staticmethod(quat2mat)
    mat2quat = staticmethod(mat2quat)
    qnorm = staticmethod(qnorm)
    qinverse = staticmethod(qinverse)
    qmult = staticmethod(qmult)


quaternions = _Quaternions()
