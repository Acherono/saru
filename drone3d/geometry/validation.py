from __future__ import annotations

import numpy as np

from .transforms import validate_finite_array, validate_rotation_matrix


def normalize_quaternion(quaternion: np.ndarray, *, ordering: str = "xyzw") -> np.ndarray:
    quaternion = validate_finite_array(quaternion, name="quaternion")
    if ordering not in {"xyzw", "wxyz"}:
        raise ValueError("ordering must be 'xyzw' or 'wxyz'.")
    if quaternion.shape != (4,):
        raise ValueError(f"quaternion must have shape (4,), got {quaternion.shape}.")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError("Quaternion norm must be positive and non-zero.")
    normalized = quaternion / norm
    if ordering == "wxyz":
        normalized = normalized
    return normalized


def quaternion_to_rotation_matrix(quaternion: np.ndarray, *, ordering: str = "xyzw") -> np.ndarray:
    normalized = normalize_quaternion(quaternion, ordering=ordering)
    if ordering == "wxyz":
        w, x, y, z = normalized
    else:
        x, y, z, w = normalized

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    rotation = np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)
    return validate_rotation_matrix(rotation)


def rotation_matrix_to_quaternion(rotation: np.ndarray, *, ordering: str = "xyzw") -> np.ndarray:
    rotation = validate_rotation_matrix(rotation)
    trace = float(np.trace(rotation))

    if trace > 0:
        scale = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        w = (rotation[2, 1] - rotation[1, 2]) / scale
        x = 0.25 * scale
        y = (rotation[0, 1] + rotation[1, 0]) / scale
        z = (rotation[0, 2] + rotation[2, 0]) / scale
    elif rotation[1, 1] > rotation[2, 2]:
        scale = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        w = (rotation[0, 2] - rotation[2, 0]) / scale
        x = (rotation[0, 1] + rotation[1, 0]) / scale
        y = 0.25 * scale
        z = (rotation[1, 2] + rotation[2, 1]) / scale
    else:
        scale = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        w = (rotation[1, 0] - rotation[0, 1]) / scale
        x = (rotation[0, 2] + rotation[2, 0]) / scale
        y = (rotation[1, 2] + rotation[2, 1]) / scale
        z = 0.25 * scale

    if ordering == "wxyz":
        return normalize_quaternion(np.array([w, x, y, z]), ordering="wxyz")
    return normalize_quaternion(np.array([x, y, z, w]), ordering="xyzw")
