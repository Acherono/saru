from __future__ import annotations

import numpy as np

from .transforms import validate_finite_array


def validate_intrinsics(intrinsics: np.ndarray) -> np.ndarray:
    intrinsics = validate_finite_array(intrinsics, name="intrinsics")
    if intrinsics.shape != (3, 3):
        raise ValueError(f"intrinsics must have shape (3, 3), got {intrinsics.shape}.")
    if not np.allclose(intrinsics[2, :], np.array([0.0, 0.0, 1.0]), atol=1e-7, rtol=0.0):
        raise ValueError("intrinsics must have bottom row [0, 0, 1].")
    if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
        raise ValueError("intrinsics focal lengths fx and fy must be positive.")
    if not np.isfinite(intrinsics[0, 2]) or not np.isfinite(intrinsics[1, 2]):
        raise ValueError("intrinsics principal point must be finite.")
    return intrinsics


def project_points(points_camera: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Project camera-frame points using normalized pixel coordinates (u right, v down)."""
    points_camera = validate_finite_array(points_camera, name="points_camera")
    intrinsics = validate_intrinsics(intrinsics)
    if points_camera.ndim != 2 or points_camera.shape[1] != 3:
        raise ValueError(f"points_camera must have shape (N, 3), got {points_camera.shape}.")
    if points_camera.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)

    z = points_camera[:, 2]
    if np.any(z <= 0):
        raise ValueError("Camera-frame points must have positive z depth.")

    projected_h = (intrinsics @ points_camera.T).T
    pixels = projected_h[:, :2] / projected_h[:, 2:3]
    return pixels


def unproject_pixels_depth(
    pixels: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    """Unproject (u, v) pixel coordinates and positive z depth into camera coordinates."""
    pixels = validate_finite_array(pixels, name="pixels")
    depth = validate_finite_array(depth, name="depth")
    intrinsics = validate_intrinsics(intrinsics)

    if pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError(f"pixels must have shape (N, 2), got {pixels.shape}.")
    if depth.ndim == 1:
        if depth.shape[0] != pixels.shape[0]:
            raise ValueError("depth length must match pixel count.")
        z = depth
    elif depth.shape == (pixels.shape[0], 1):
        z = depth[:, 0]
    else:
        raise ValueError(f"depth must have shape (N,) or (N, 1), got {depth.shape}.")

    if np.any(z <= 0):
        raise ValueError("Depth values must be positive.")

    u = pixels[:, 0]
    v = pixels[:, 1]
    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]
    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.column_stack((x, y, z))


def project_points_impl(points_camera: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    points_camera = validate_finite_array(points_camera, name="points_camera")
    intrinsics = validate_intrinsics(intrinsics)
    if points_camera.ndim != 2 or points_camera.shape[1] != 3:
        raise ValueError(f"points_camera must have shape (N, 3), got {points_camera.shape}.")
    if points_camera.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    z = points_camera[:, 2]
    if np.any(z <= 0):
        raise ValueError("Camera-frame points must have positive z depth.")
    projected_h = (intrinsics @ points_camera.T).T
    return projected_h[:, :2] / projected_h[:, 2:3]


def project_points(points_camera: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    return project_points_impl(points_camera, intrinsics)


def project_and_unproject_round_trip(
    pixels: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    points = unproject_pixels_depth(pixels, depth, intrinsics)
    return project_points_impl(points, intrinsics)
