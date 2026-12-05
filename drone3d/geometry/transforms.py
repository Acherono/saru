from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def validate_finite_array(value: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    return array


def validate_rotation_matrix(rotation: np.ndarray, *, atol: float = 1e-7) -> np.ndarray:
    rotation = validate_finite_array(rotation, name="rotation")
    if rotation.shape != (3, 3):
        raise ValueError(f"rotation must have shape (3, 3), got {rotation.shape}.")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=atol, rtol=0.0):
        raise ValueError("rotation is not orthonormal.")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=atol, rtol=0.0):
        raise ValueError("rotation determinant must be +1.")
    return rotation


def validate_homogeneous_transform(transform: np.ndarray, *, name: str = "transform") -> np.ndarray:
    transform = validate_finite_array(transform, name=name)
    if transform.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4, 4), got {transform.shape}.")
    if not np.allclose(transform[3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-7, rtol=0.0):
        raise ValueError(f"{name} must have homogeneous bottom row [0, 0, 0, 1].")
    validate_rotation_matrix(transform[:3, :3])
    return transform


@dataclass(frozen=True)
class SE3:
    """Rigid transform T_A_B: p_A = T_A_B @ p_B."""

    matrix: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "matrix", validate_homogeneous_transform(self.matrix, name="SE3 transform"))

    @classmethod
    def identity(cls) -> "SE3":
        return cls(np.eye(4, dtype=np.float64))

    @classmethod
    def from_rotation_translation(cls, rotation: np.ndarray, translation: np.ndarray) -> "SE3":
        rotation = validate_rotation_matrix(rotation)
        translation = validate_finite_array(translation, name="translation")
        if translation.shape != (3,):
            raise ValueError(f"translation must have shape (3,), got {translation.shape}.")
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = translation
        return cls(matrix)

    @property
    def rotation(self) -> np.ndarray:
        return self.matrix[:3, :3].copy()

    @property
    def translation(self) -> np.ndarray:
        return self.matrix[:3, 3].copy()

    def inverse(self) -> "SE3":
        rotation = self.rotation.T
        translation = -rotation @ self.translation
        return SE3.from_rotation_translation(rotation, translation)

    def compose(self, other: "SE3") -> "SE3":
        """Compose T_A_B @ T_B_C to return T_A_C."""
        if not isinstance(other, SE3):
            raise TypeError("other must be an SE3 instance.")
        return SE3(self.matrix @ other.matrix)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        points = validate_finite_array(points, name="points")
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {points.shape}.")
        if points.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float64)
        homogeneous = np.column_stack((points, np.ones(points.shape[0], dtype=np.float64)))
        transformed = (self.matrix @ homogeneous.T).T
        return transformed[:, :3]

    @staticmethod
    def invert_transform(transform: "SE3") -> "SE3":
        rotation = transform.rotation
        translation = transform.translation
        inverse = np.eye(4, dtype=np.float64)
        inverse[:3, :3] = rotation.T
        inverse[:3, 3] = -rotation.T @ translation
        return SE3(inverse)


def se3_from_rotation_translation(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return SE3.from_rotation_translation(rotation, translation).matrix


def se3_inverse(transform: np.ndarray) -> np.ndarray:
    return SE3(transform).inverse().matrix


def se3_compose(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return SE3(validate_homogeneous_transform(left)).compose(SE3(validate_homogeneous_transform(right))).matrix


def se3_transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return SE3(transform).transform_points(points)


def extract_se3_rotation_translation(transform: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    transform = validate_homogeneous_transform(transform, name="SE3 transform")
    return transform[:3, :3].copy(), transform[:3, 3].copy()


@dataclass(frozen=True)
class Sim3:
    """Similarity transform p_A = s * R @ p_B + t, with s > 0."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        scale = float(self.scale)
        if not np.isfinite(scale):
            raise ValueError("Sim3 scale must be finite.")
        if scale <= 0:
            raise ValueError("Sim3 scale must be positive.")
        object.__setattr__(self, "scale", scale)
        rotation_copy = np.array(validate_rotation_matrix(self.rotation), dtype=np.float64, copy=True)
        rotation_copy.setflags(write=False)
        object.__setattr__(self, "rotation", rotation_copy)
        translation = validate_finite_array(self.translation, name="translation")
        if translation.shape != (3,):
            raise ValueError(f"translation must have shape (3,), got {translation.shape}.")
        translation_copy = np.array(translation, dtype=np.float64, copy=True)
        translation_copy.setflags(write=False)
        object.__setattr__(self, "translation", translation_copy)

    @property
    def matrix(self) -> np.ndarray:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = self.scale * self.rotation
        matrix[:3, 3] = self.translation
        return matrix

    @classmethod
    def identity(cls) -> "Sim3":
        return cls(1.0, np.eye(3), np.zeros(3))

    def inverse(self) -> "Sim3":
        inverse_rotation = self.rotation.T
        inverse_scale = 1.0 / self.scale
        inverse_translation = -(inverse_scale * (inverse_rotation @ self.translation))
        return Sim3(inverse_scale, inverse_rotation, inverse_translation)

    def compose(self, other: "Sim3") -> "Sim3":
        """Compose self A <- B and other B <- C to produce A <- C."""
        if not isinstance(other, Sim3):
            raise TypeError("other must be a Sim3 instance.")
        scale = self.scale * other.scale
        rotation = self.rotation @ other.rotation
        translation = self.scale * (self.rotation @ other.translation) + self.translation
        return Sim3(scale, rotation, translation)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        points = validate_finite_array(points, name="points")
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {points.shape}.")
        if points.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float64)
        return self.scale * (points @ self.rotation.T) + self.translation


def sim3_transform_points(scale: float, rotation: np.ndarray, translation: np.ndarray, points: np.ndarray) -> np.ndarray:
    return Sim3(scale, rotation, translation).transform_points(points)


@dataclass(frozen=True)
class UmeyamaResult:
    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    residual_rmse: float
    residual_errors: np.ndarray
    source_rank: int = 0
    target_rank: int = 0
    numerical_rank_tolerance: float = 0.0
    reflection_detected: bool = False
    reflection_corrected: bool = False
    reflection_ambiguous: bool = False

    def __post_init__(self) -> None:
        result_rotation = np.array(validate_rotation_matrix(self.rotation), dtype=np.float64, copy=True)
        result_rotation.setflags(write=False)
        result_translation = np.array(validate_finite_array(self.translation, name="translation"), dtype=np.float64, copy=True)
        result_translation.setflags(write=False)
        result_errors = np.array(validate_finite_array(self.residual_errors, name="residual_errors"), dtype=np.float64, copy=True)
        result_errors.setflags(write=False)
        object.__setattr__(self, "rotation", result_rotation)
        object.__setattr__(self, "translation", result_translation)
        object.__setattr__(self, "residual_errors", result_errors)

    @property
    def sim3(self) -> Sim3:
        return Sim3(self.scale, self.rotation, self.translation)

    @property
    def matrix(self) -> np.ndarray:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = self.scale * self.rotation
        matrix[:3, 3] = self.translation
        return matrix

    @property
    def residual(self) -> np.ndarray:
        return self.residual_errors.copy()

    @property
    def rank(self) -> int:
        return min(self.source_rank, self.target_rank)

    @property
    def was_reflection_corrected(self) -> bool:
        return self.reflection_corrected


def umeyama_alignment(
    source: np.ndarray,
    target: np.ndarray,
    *,
    with_scale: bool = True,
) -> UmeyamaResult:
    """Align source points to target: target ~= s R source + t."""
    source = validate_finite_array(source, name="source")
    target = validate_finite_array(target, name="target")

    if source.ndim != 2 or source.shape[1] != 3:
        raise ValueError(f"source must have shape (N, 3), got {source.shape}.")
    if target.ndim != 2 or target.shape[1] != 3:
        raise ValueError(f"target must have shape (N, 3), got {target.shape}.")
    if source.shape != target.shape:
        raise ValueError(f"source and target shapes must match, got {source.shape} and {target.shape}.")

    count = source.shape[0]
    if count < 3:
        raise ValueError("Umeyama alignment requires at least 3 matching point pairs.")

    source_centered = source - np.mean(source, axis=0)
    target_centered = target - np.mean(target, axis=0)

    source_singular_values_full = np.linalg.svd(source_centered, compute_uv=False)
    target_singular_values_full = np.linalg.svd(target_centered, compute_uv=False)

    eps = np.finfo(np.float64).eps
    source_largest = float(source_singular_values_full[0]) if source_singular_values_full.size else 0.0
    target_largest = float(target_singular_values_full[0]) if target_singular_values_full.size else 0.0
    source_singular_scale = source_largest if source_largest > 0 else 1.0
    target_singular_scale = target_largest if target_largest > 0 else 1.0
    rank_tolerance = eps * max(source_centered.shape) * source_singular_scale
    target_rank_tolerance = eps * max(target_centered.shape) * target_singular_scale

    source_singular_values = source_singular_values_full
    target_singular_values = target_singular_values_full
    source_rank = int(np.sum(source_singular_values > rank_tolerance))
    target_rank = int(np.sum(target_singular_values > target_rank_tolerance))

    if source_rank == 0 or target_rank == 0:
        raise ValueError("Degenerate point configuration: rank 0 (coincident or zero-variance points).")
    if source_rank == 1 or target_rank == 1:
        raise ValueError("Degenerate point configuration: rank 1 (collinear points).")
    if source_rank != target_rank:
        raise ValueError(
            f"Source and target point ranks differ: source rank {source_rank}, target rank {target_rank}."
        )

    source_variance = float(np.sum(source_centered * source_centered) / count)

    covariance = source_centered.T @ target_centered / count
    u, singular_values, vt = np.linalg.svd(covariance)

    correction = np.eye(3, dtype=np.float64)
    unconstrained = u @ vt
    reflection_detected = bool(np.linalg.det(unconstrained) < 0)
    if reflection_detected:
        correction[2, 2] = -1.0

    rotation_source_to_target = vt.T @ correction @ u.T

    if with_scale:
        scale = float(
            np.trace(correction @ np.diag(singular_values))
            / source_variance
        )
    else:
        scale = 1.0

    if not np.isfinite(scale):
        raise ValueError("Umeyama alignment produced a non-finite scale.")
    if scale <= 0:
        raise ValueError("Umeyama alignment produced a non-positive scale.")

    rotation_source_to_target = validate_rotation_matrix(rotation_source_to_target)
    translation = np.mean(target, axis=0) - scale * (
        rotation_source_to_target @ np.mean(source, axis=0)
    )

    aligned = scale * (source @ rotation_source_to_target.T) + translation
    residual_errors = np.linalg.norm(target - aligned, axis=1)
    residual_rmse = float(np.sqrt(np.mean(residual_errors ** 2)))

    return UmeyamaResult(
        scale=scale,
        rotation=rotation_source_to_target,
        translation=translation,
        residual_rmse=residual_rmse,
        residual_errors=residual_errors,
        source_rank=source_rank,
        target_rank=target_rank,
        numerical_rank_tolerance=max(rank_tolerance, target_rank_tolerance),
        reflection_detected=reflection_detected,
        reflection_corrected=reflection_detected,
        reflection_ambiguous=(source_rank == 2 or target_rank == 2),
    )
