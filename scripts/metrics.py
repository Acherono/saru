"""
Metriken & Evaluierung fuer Trajektorien und 3D-Rekonstruktionen.

Enthaelt:
- Umeyama-Alignment (Sim(3)): Skalierung, Rotation und Translation zur 
  Ausrichtung von schaetzungsbasierten Trajektorien an die Ground Truth.
- ATE (Absolute Trajectory Error): Absoluter Positionsfehler (RMSE, Mean, Median).
- RPE (Relative Pose Error): Relativer Fehler ueber feste Frame-Distanzen (Drift).
"""

from __future__ import annotations
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from postprocessing import statistical_outlier_removal
from drone3d.geometry import umeyama_alignment as geometry_umeyama_alignment
import numpy as np


def umeyama_alignment(
    model: np.ndarray,
    target: np.ndarray,
    with_scale: bool = True
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Berechnet die optimale Sim(3)-Transformation (Skalierung s, Rotation R, Translation t),
    die 'model' optimal auf 'target' ausrichtet (Minimierung der quadrierten Abstaende).

    Args:
        model: Schaetzung der Kameraschwerpunkte (N, 3)
        target: Ground-Truth Kameraschwerpunkte (N, 3)
        with_scale: Falls True, wird zusaetzlich der Skalierungsfaktor s optimiert (Sim(3) statt SE(3)).

    Returns:
        s: Skalierungsfaktor (float)
        R: Rotationsmatrix (3, 3)
        t: Translationsvektor (3,)
    """
    assert model.shape == target.shape, f"Formate stimmen nicht ueberein: {model.shape} vs {target.shape}"
    assert model.shape[1] == 3, f"Punkte muessen 3D sein, erhalten: {model.shape}"

    result = geometry_umeyama_alignment(model, target, with_scale=with_scale)
    return float(result.scale), result.rotation, result.translation


def _json_safe_float(value: float, *, name: str) -> float:
    converted = float(value)
    if not np.isfinite(converted):
        raise ValueError(f"[Metrics] {name} must be finite; received {converted}.")
    return converted


def _position_metric_metadata(
    *,
    metric_name: str,
    mathematical_definition: str,
    alignment_method: str,
    frame_ids: Optional[list[int]],
    matched_position_count: int,
    excluded_invalid_count: int,
    scale_value: Optional[float] = None,
    scale_direction: Optional[str] = None,
    availability_status: str = "AVAILABLE",
    invalid_reason: Optional[str] = None,
    scientific_limitations: Optional[list[str]] = None,
) -> Dict[str, Any]:
    if availability_status not in {"AVAILABLE", "INVALID", "UNAVAILABLE"}:
        raise ValueError("Metric availability_status must be AVAILABLE, INVALID, or UNAVAILABLE.")
    if availability_status == "AVAILABLE" and scale_value is not None:
        scale_value = _json_safe_float(scale_value, name="scale_value")
    return {
        "metric_name": metric_name,
        "mathematical_definition": mathematical_definition,
        "alignment_method": alignment_method,
        "matched_position_count": int(matched_position_count),
        "matched_frame_ids": list(frame_ids) if frame_ids is not None else [],
        "excluded_invalid_count": int(excluded_invalid_count),
        "scale_value": scale_value,
        "scale_direction": scale_direction,
        "availability_status": availability_status,
        "invalid_reason": invalid_reason,
        "scientific_limitations": list(scientific_limitations or []),
    }


def transform_points(points: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Wendet Sim(3)-Transformation s * R * P + t auf ein Punktfeld (N, 3) an."""
    return s * (points @ R.T) + t


def compute_ate(
    gt_positions: np.ndarray,
    pred_positions: np.ndarray,
    align: bool = True,
    with_scale: bool = True,
    frame_ids: Optional[list[int]] = None,
) -> Dict[str, float | None | bool | list[int] | str | dict[str, Any]]:
    """
    Berechnet den Absolute Trajectory Error (ATE) fuer die Trajektorie.

    Invalid/insufficient data is represented by None values together with
    ate_valid=False instead of silently returning zero-error metrics.
    """
    if frame_ids is not None:
        if len(frame_ids) != len(gt_positions):
            raise ValueError("frame_ids length must match the position sample count.")
        if len(frame_ids) != len(set(frame_ids)):
            raise ValueError("frame_ids must be unique.")

    if gt_positions.shape != pred_positions.shape:
        raise ValueError(
            f"[Metrics] GT and prediction positions must have the same shape, got {gt_positions.shape} vs {pred_positions.shape}."
        )
    if gt_positions.ndim != 2 or gt_positions.shape[1] != 3:
        raise ValueError(
            f"[Metrics] Expected positions with shape (N, 3), got {gt_positions.shape}."
        )
    if gt_positions.size == 0:
        metric_name = "Sim(3)-aligned position ATE" if align and with_scale else "Rigidly aligned position ATE" if align else "Direct position error"
        return {
            "ate_rmse": None,
            "ate_mean": None,
            "ate_median": None,
            "ate_std": None,
            "ate_min": None,
            "ate_max": None,
            "sim3_scale": None,
            "ate_valid": False,
            **_position_metric_metadata(
                metric_name=metric_name,
                mathematical_definition="rmse(||gt_position - aligned_prediction_position||)" if align else "rmse(||gt_position - prediction_position||)",
                alignment_method="Umeyama Sim(3)" if align and with_scale else "Umeyama rigid SE(3)" if align else "None",
                frame_ids=frame_ids,
                matched_position_count=0,
                excluded_invalid_count=int(len(gt_positions)),
                scale_direction="ground_truth ~= scale * prediction" if align and with_scale else None,
                availability_status="INVALID",
                invalid_reason="No matched position samples.",
                scientific_limitations=["Position-only metric; not a full 6-DoF pose ATE."],
            ),
        }
    if not np.all(np.isfinite(gt_positions)) or not np.all(np.isfinite(pred_positions)):
        return {
            "ate_rmse": None,
            "ate_mean": None,
            "ate_median": None,
            "ate_std": None,
            "ate_min": None,
            "ate_max": None,
            "sim3_scale": None,
            "ate_valid": False,
            **_position_metric_metadata(
                metric_name="Sim(3)-aligned position ATE" if align and with_scale else "Rigidly aligned position ATE" if align else "Direct position error",
                mathematical_definition="rmse(||gt_position - aligned_prediction_position||)" if align else "rmse(||gt_position - prediction_position||)",
                alignment_method="Umeyama Sim(3)" if align and with_scale else "Umeyama rigid SE(3)" if align else "None",
                frame_ids=frame_ids,
                matched_position_count=int(len(gt_positions)),
                excluded_invalid_count=int(len(gt_positions)),
                scale_direction="ground_truth ~= scale * prediction" if align and with_scale else None,
                availability_status="INVALID",
                invalid_reason="Matched positions contain NaN or Infinity.",
                scientific_limitations=["Position-only metric; not a full 6-DoF pose ATE."],
            ),
        }
    if align and len(gt_positions) < 3:
        return {
            "ate_rmse": None,
            "ate_mean": None,
            "ate_median": None,
            "ate_std": None,
            "ate_min": None,
            "ate_max": None,
            "sim3_scale": None,
            "ate_valid": False,
            **_position_metric_metadata(
                metric_name="Sim(3)-aligned position ATE" if align and with_scale else "Rigidly aligned position ATE" if align else "Direct position error",
                mathematical_definition="rmse(||gt_position - aligned_prediction_position||)" if align else "rmse(||gt_position - prediction_position||)",
                alignment_method="Umeyama Sim(3)" if align and with_scale else "Umeyama rigid SE(3)" if align else "None",
                frame_ids=frame_ids,
                matched_position_count=int(len(gt_positions)),
                excluded_invalid_count=int(len(gt_positions)),
                scale_direction="ground_truth ~= scale * prediction" if align and with_scale else None,
                availability_status="INVALID",
                invalid_reason="At least 3 valid position samples are required for alignment.",
                scientific_limitations=["Position-only metric; not a full 6-DoF pose ATE."],
            ),
        }

    if align:
        s, R, t = umeyama_alignment(pred_positions, gt_positions, with_scale=with_scale)
        pred_aligned = transform_points(pred_positions, s, R, t)
    else:
        s, R, t = 1.0, np.eye(3), np.zeros(3)
        pred_aligned = pred_positions

    errors = np.linalg.norm(gt_positions - pred_aligned, axis=1)

    return {
        "ate_rmse": float(np.sqrt(np.mean(errors**2))),
        "ate_mean": float(np.mean(errors)),
        "ate_median": float(np.median(errors)),
        "ate_std": float(np.std(errors)),
        "ate_min": float(np.min(errors)),
        "ate_max": float(np.max(errors)),
        "sim3_scale": s,
        "ate_valid": True,
        "metric_name": "Sim(3)-aligned position ATE" if align and with_scale else "Rigidly aligned position ATE" if align else "Direct position error",
        "mathematical_definition": "rmse(||gt_position - aligned_prediction_position||)" if align else "rmse(||gt_position - prediction_position||)",
        "alignment_method": "Umeyama Sim(3)" if align and with_scale else "Umeyama rigid SE(3)" if align else "None",
        "scale_direction": "ground_truth ~= scale * prediction" if align and with_scale else None,
        "matched_frame_ids": list(frame_ids) if frame_ids is not None else None,
        "matched_position_count": int(len(gt_positions)),
        "excluded_invalid_count": 0,
        "scientific_limitations": [
            "Position-only metric; not a full 6-DoF pose ATE.",
            "Coordinate reference point and vertical datum remain unverified.",
        ] if align else [
            "Position-only metric; coordinate frames must already be compatible.",
            "Coordinate reference point and vertical datum remain unverified.",
        ],
        "availability_status": "AVAILABLE",
        "invalid_reason": None,
        "scale_value": (_json_safe_float(s, name="scale_value") if align and with_scale else None),
        "excluded_invalid_count": 0,
    }


def compute_pairwise_scale(
    gt_positions: np.ndarray,
    pred_positions: np.ndarray,
    frame_ids: Optional[list[int]] = None,
) -> Dict[str, float | None | bool | list[int] | str | dict[str, Any]]:
    """Estimates GT-distance = scale * prediction-distance using all pairs."""
    if frame_ids is not None:
        if len(frame_ids) != len(gt_positions):
            raise ValueError("frame_ids length must match the position sample count.")
        if len(frame_ids) != len(set(frame_ids)):
            raise ValueError("frame_ids must be unique.")

    if gt_positions.shape != pred_positions.shape:
        raise ValueError(
            f"[Metrics] GT and prediction positions must have the same shape, got {gt_positions.shape} vs {pred_positions.shape}."
        )
    if gt_positions.ndim != 2 or gt_positions.shape[1] != 3:
        raise ValueError(
            f"[Metrics] Expected positions with shape (N, 3), got {gt_positions.shape}."
        )
    if gt_positions.shape[0] < 2:
        return {
            "pairwise_scale": None,
            "pairwise_residual_rmse": None,
            "pairwise_mean_ratio": None,
            "pairwise_median_ratio": None,
            "pairwise_valid": False,
            **_position_metric_metadata(
                metric_name="Position pairwise scale diagnostic",
                mathematical_definition="least_squares scale = sum(d_pred*d_gt)/sum(d_pred^2)",
                alignment_method="None; pairwise 3D Euclidean distances",
                frame_ids=frame_ids,
                matched_position_count=int(gt_positions.shape[0]),
                excluded_invalid_count=int(gt_positions.shape[0]),
                scale_direction="ground_truth_distance ~= scale * prediction_distance",
                availability_status="INVALID",
                invalid_reason="At least 2 valid position samples are required.",
                scientific_limitations=["Position-only scale diagnostic; coordinate reference point and vertical datum remain unverified."],
            ),
        }
    if not np.all(np.isfinite(gt_positions)) or not np.all(np.isfinite(pred_positions)):
        return {
            "pairwise_scale": None,
            "pairwise_residual_rmse": None,
            "pairwise_mean_ratio": None,
            "pairwise_median_ratio": None,
            "pairwise_valid": False,
            **_position_metric_metadata(
                metric_name="Position pairwise scale diagnostic",
                mathematical_definition="least_squares scale = sum(d_pred*d_gt)/sum(d_pred^2)",
                alignment_method="None; pairwise 3D Euclidean distances",
                frame_ids=frame_ids,
                matched_position_count=int(gt_positions.shape[0]),
                excluded_invalid_count=int(gt_positions.shape[0]),
                scale_direction="ground_truth_distance ~= scale * prediction_distance",
                availability_status="INVALID",
                invalid_reason="Matched positions contain NaN or Infinity.",
                scientific_limitations=["Position-only scale diagnostic; coordinate reference point and vertical datum remain unverified."],
            ),
        }

    from itertools import combinations

    pred_distances = []
    gt_distances = []
    for i, j in combinations(range(len(gt_positions)), 2):
        pred_distance = float(np.linalg.norm(pred_positions[j] - pred_positions[i]))
        gt_distance = float(np.linalg.norm(gt_positions[j] - gt_positions[i]))
        if pred_distance <= 0:
            continue
        pred_distances.append(pred_distance)
        gt_distances.append(gt_distance)

    pred_distances = np.asarray(pred_distances, dtype=np.float64)
    gt_distances = np.asarray(gt_distances, dtype=np.float64)
    if len(pred_distances) == 0:
        return {
            "pairwise_scale": None,
            "pairwise_residual_rmse": None,
            "pairwise_mean_ratio": None,
            "pairwise_median_ratio": None,
            "pairwise_valid": False,
            **_position_metric_metadata(
                metric_name="Position pairwise scale diagnostic",
                mathematical_definition="least_squares scale = sum(d_pred*d_gt)/sum(d_pred^2)",
                alignment_method="None; pairwise 3D Euclidean distances",
                frame_ids=frame_ids,
                matched_position_count=int(gt_positions.shape[0]),
                excluded_invalid_count=int(gt_positions.shape[0]),
                scale_direction="ground_truth_distance ~= scale * prediction_distance",
                availability_status="INVALID",
                invalid_reason="No positive prediction pairwise distances are available.",
                scientific_limitations=["Position-only scale diagnostic; coordinate reference point and vertical datum remain unverified."],
            ),
        }

    scale = float(pred_distances @ gt_distances / (pred_distances @ pred_distances))
    ratios = gt_distances / pred_distances
    residual_rmse = float(np.sqrt(np.mean((gt_distances - scale * pred_distances) ** 2)))
    return {
        "pairwise_scale": scale,
        "pairwise_residual_rmse": residual_rmse,
        "pairwise_mean_ratio": float(np.mean(ratios)),
        "pairwise_median_ratio": float(np.median(ratios)),
        "pairwise_valid": True,
        "metric_name": "Position pairwise scale diagnostic",
        "mathematical_definition": "least_squares scale = sum(d_pred*d_gt)/sum(d_pred^2)",
        "scale_direction": "ground_truth_distance ~= scale * prediction_distance",
        "matched_frame_ids": list(frame_ids) if frame_ids is not None else None,
        "matched_position_count": int(len(gt_positions)),
        "excluded_invalid_count": 0,
        "scientific_limitations": [
            "Position-only scale diagnostic; coordinate reference point and vertical datum remain unverified.",
            "Does not establish a universal sequence or model scale correction.",
        ],
        "availability_status": "AVAILABLE",
        "invalid_reason": None,
        "scale_value": _json_safe_float(scale, name="pairwise_scale"),
        "excluded_invalid_count": 0,
    }


def compute_rpe(
    gt_poses: np.ndarray,
    pred_poses: np.ndarray,
    delta: int = 1,
    orientation_gt_valid: bool = True,
) -> Dict[str, float | None | bool | str]:
    """
    Berechnet den Relative Pose Error (RPE) ueber einen Schrittabstand delta.

    Insufficient data is reported as invalid/unavailable instead of zero error.
    """
    if not orientation_gt_valid:
        return {
            "rpe_status": "UNAVAILABLE",
            "rpe_unavailable_reason": "ground-truth orientation is unresolved",
            "rpe_trans_rmse": None,
            "rpe_trans_mean": None,
            "rpe_rot_rmse_deg": None,
            "rpe_rot_mean_deg": None,
            "rpe_valid": False,
        }
    if gt_poses.shape != pred_poses.shape:
        raise ValueError(
            f"[Metrics] GT and prediction poses must have the same shape, got {gt_poses.shape} vs {pred_poses.shape}."
        )
    if gt_poses.ndim != 3 or gt_poses.shape[1:] != (4, 4):
        raise ValueError(
            f"[Metrics] Expected poses with shape (N, 4, 4), got {gt_poses.shape}."
        )
    if not np.all(np.isfinite(gt_poses)) or not np.all(np.isfinite(pred_poses)):
        return {
            "rpe_status": "INVALID",
            "rpe_trans_rmse": None,
            "rpe_trans_mean": None,
            "rpe_rot_rmse_deg": None,
            "rpe_rot_mean_deg": None,
            "rpe_valid": False,
        }
    n = len(gt_poses)
    if delta <= 0 or n <= delta:
        return {
            "rpe_status": "INVALID",
            "rpe_trans_rmse": None,
            "rpe_trans_mean": None,
            "rpe_rot_rmse_deg": None,
            "rpe_rot_mean_deg": None,
            "rpe_valid": False,
        }

    trans_errors = []
    rot_errors_deg = []

    for i in range(n - delta):
        E_gt = np.linalg.inv(gt_poses[i]) @ gt_poses[i + delta]
        E_pred = np.linalg.inv(pred_poses[i]) @ pred_poses[i + delta]
        E_diff = np.linalg.inv(E_pred) @ E_gt

        trans_err = np.linalg.norm(E_diff[:3, 3])
        trans_errors.append(trans_err)

        R_diff = E_diff[:3, :3]
        cos_angle = np.clip((np.trace(R_diff) - 1.0) / 2.0, -1.0, 1.0)
        angle_rad = np.arccos(cos_angle)
        rot_errors_deg.append(np.degrees(angle_rad))

    trans_errors = np.array(trans_errors)
    rot_errors_deg = np.array(rot_errors_deg)

    return {
        "rpe_status": "AVAILABLE",
        "rpe_trans_rmse": float(np.sqrt(np.mean(trans_errors**2))),
        "rpe_trans_mean": float(np.mean(trans_errors)),
        "rpe_rot_rmse_deg": float(np.sqrt(np.mean(rot_errors_deg**2))),
        "rpe_rot_mean_deg": float(np.mean(rot_errors_deg)),
        "rpe_valid": True,
    }


def evaluate_reconstruction(
    result_npz_path: Union[str, Path],
    gt_poses: np.ndarray,
    gt_frame_ids: np.ndarray | list[int],
    out_dir: Optional[Union[str, Path]] = None,
    clean_point_cloud: bool = True,
    sor_k: int = 20,
    sor_std_ratio: float = 2.0,
    save_cleaned_npz: bool = False,
    orientation_gt_valid: bool = True,
) -> Dict[str, float | int | None | bool | list[int]]:
    """
    Laedt ein ReconstructionResult (.npz), fuehrt optional SOR-Bereinigung auf der Punktwolke
    aus und berechnet ATE & RPE gegen die Ground Truth.

    Args:
        result_npz_path: Pfad zur .npz Datei der Rekonstruktion
        gt_poses: (N, 4, 4) SE(3) ground-truth poses
        gt_frame_ids: Stable frame IDs in the same order as gt_poses
        out_dir: Optionaler Speicherort fuer das Ergebnis-JSON
        clean_point_cloud: Ob SOR-Bereinigung auf der Punktwolke angewendet werden soll
        sor_k: Anzahl der k-naechsten Nachbarn fuer SOR
        sor_std_ratio: Standardabweichungs-Schwellenwert fuer SOR
        save_cleaned_npz: Speichert eine neue '_cleaned.npz' Datei ohne Ausreisser
        orientation_gt_valid: Whether full ground-truth rotations are verified

    Returns:
        Evaluationsmetriken computed over the sorted intersection of frame IDs.
    """
    result_npz_path = Path(result_npz_path)
    data = np.load(result_npz_path)
    pred_poses = data.get("camera_poses")
    pred_frame_ids = data.get("frame_ids")

    if pred_poses is None or pred_frame_ids is None:
        raise ValueError(
            f"[Metrics] Reconstruction file must contain camera_poses and frame_ids: {result_npz_path}"
        )

    pred_poses = np.asarray(pred_poses, dtype=np.float64)
    gt_poses = np.asarray(gt_poses, dtype=np.float64)
    if pred_poses.ndim != 3 or pred_poses.shape[1:] != (4, 4):
        raise ValueError(
            f"[Metrics] Expected prediction poses with shape (N, 4, 4), got {pred_poses.shape}."
        )
    if gt_poses.ndim != 3 or gt_poses.shape[1:] != (4, 4):
        raise ValueError(
            f"[Metrics] Expected ground-truth poses with shape (N, 4, 4), got {gt_poses.shape}."
        )

    def validate_frame_ids(
        frame_ids: np.ndarray,
        expected_length: int,
        label: str,
    ) -> list[int]:
        ids = np.asarray(frame_ids)
        if ids.ndim != 1:
            raise ValueError(f"[Metrics] {label} frame IDs must be one-dimensional, got {ids.shape}.")
        if len(ids) != expected_length:
            raise ValueError(
                f"[Metrics] {label} frame IDs ({len(ids)}) and poses ({expected_length}) must match."
            )
        if len(ids) == 0:
            return []
        if not np.issubdtype(ids.dtype, np.integer):
            if not np.issubdtype(ids.dtype, np.number) or not np.all(np.isfinite(ids)):
                raise ValueError(f"[Metrics] {label} frame IDs must be finite integers.")
            if not np.all(ids == np.floor(ids)):
                raise ValueError(f"[Metrics] {label} frame IDs must be integers.")
        normalized_ids = [int(frame_id) for frame_id in ids]
        if len(set(normalized_ids)) != len(normalized_ids):
            raise ValueError(f"[Metrics] Duplicate {label} frame IDs are not allowed.")
        return normalized_ids

    pred_ids = validate_frame_ids(pred_frame_ids, len(pred_poses), "prediction")
    gt_ids = validate_frame_ids(gt_frame_ids, len(gt_poses), "ground-truth")
    pred_pose_by_id = dict(zip(pred_ids, pred_poses))
    gt_pose_by_id = dict(zip(gt_ids, gt_poses))
    matched_frame_ids = [
        frame_id
        for frame_id in gt_ids
        if frame_id in pred_pose_by_id
    ]
    pred_poses_sub = (
        np.stack([pred_pose_by_id[frame_id] for frame_id in matched_frame_ids])
        if matched_frame_ids
        else np.empty((0, 4, 4))
    )
    gt_poses_sub = (
        np.stack([gt_pose_by_id[frame_id] for frame_id in matched_frame_ids])
        if matched_frame_ids
        else np.empty((0, 4, 4))
    )

    # 1. Punktwolken-Bereinigung mittels SOR (falls vorhanden)
    point_cloud = data.get("point_cloud")
    confidence = data.get("confidence")
    pc_metrics = {}

    if clean_point_cloud and point_cloud is not None and len(point_cloud) > 0:
        point_cloud = np.asarray(point_cloud)
        if point_cloud.ndim != 2 or point_cloud.shape[1:] != (3,):
            raise ValueError(
                f"[Metrics] point_cloud must have shape (N, 3), got {point_cloud.shape}."
            )
        if not np.issubdtype(point_cloud.dtype, np.number):
            raise ValueError(
                f"[Metrics] point_cloud must contain numeric values, got dtype {point_cloud.dtype}."
            )
        if not np.all(np.isfinite(point_cloud)):
            raise ValueError("[Metrics] point_cloud contains NaN or Inf values.")

        attrs = None

        if confidence is not None:
            confidence = np.asarray(confidence)
            if confidence.size == 0:
                if confidence.ndim != 1:
                    raise ValueError(
                        f"[Metrics] empty confidence must be one-dimensional, got {confidence.shape}."
                    )
                confidence = None
            else:
                if confidence.ndim != 1:
                    raise ValueError(
                        f"[Metrics] confidence must be one-dimensional, got {confidence.shape}."
                    )
                if len(confidence) != len(point_cloud):
                    raise ValueError(
                        "[Metrics] confidence must have exactly one entry per point: "
                        f"got {len(confidence)} entries for {len(point_cloud)} points."
                    )
                if not np.issubdtype(confidence.dtype, np.number):
                    raise ValueError(
                        f"[Metrics] confidence must contain numeric values, got dtype {confidence.dtype}."
                    )
                if not np.all(np.isfinite(confidence)):
                    raise ValueError("[Metrics] confidence contains NaN or Inf values.")
                attrs = {"confidence": confidence}

        point_frame_ids = data.get("point_frame_ids")
        if point_frame_ids is not None:
            point_frame_ids = np.asarray(point_frame_ids)
            if point_frame_ids.size == 0:
                if point_frame_ids.ndim != 1:
                    raise ValueError(
                        f"[Metrics] empty point_frame_ids must be one-dimensional, got {point_frame_ids.shape}."
                    )
                point_frame_ids = None
            else:
                if point_frame_ids.ndim != 1:
                    raise ValueError(
                        f"[Metrics] point_frame_ids must be one-dimensional, got {point_frame_ids.shape}."
                    )
                if len(point_frame_ids) != len(point_cloud):
                    raise ValueError(
                        "[Metrics] point_frame_ids must have exactly one entry per point: "
                        f"got {len(point_frame_ids)} entries for {len(point_cloud)} points."
                    )
                if np.issubdtype(point_frame_ids.dtype, np.bool_) or not np.issubdtype(
                    point_frame_ids.dtype, np.integer
                ):
                    raise ValueError(
                        f"[Metrics] point_frame_ids must contain integer identifiers, got dtype {point_frame_ids.dtype}."
                    )
                attrs = dict(attrs or {})
                attrs["point_frame_ids"] = point_frame_ids

        clean_pts, clean_attrs, inliers = statistical_outlier_removal(
            points=point_cloud,
            k=sor_k,
            std_ratio=sor_std_ratio,
            attributes=attrs,
        )

        num_raw = len(point_cloud)
        num_clean = len(clean_pts)
        num_outliers = num_raw - num_clean
        outlier_ratio = (num_outliers / num_raw) * 100 if num_raw > 0 else 0.0

        print(
            f"[Metrics] SOR-Bereinigung ({result_npz_path.name}): "
            f"{num_outliers}/{num_raw} Outlier entfernt ({outlier_ratio:.1f}%)."
        )

        # Metriken zur Punktwolken-Qualitaet festhalten
        pc_metrics = {
            "pc_raw_points": num_raw,
            "pc_clean_points": num_clean,
            "pc_outliers_removed": num_outliers,
            "pc_outlier_ratio_pct": round(outlier_ratio, 2),
        }

        # Falls gefordert, speichere die bereinigte Punktwolke als neue .npz
        if save_cleaned_npz:
            cleaned_npz_path = result_npz_path.parent / f"{result_npz_path.stem}_cleaned.npz"
            save_dict = dict(data)
            if confidence is None:
                save_dict.pop("confidence", None)
            if point_frame_ids is None:
                save_dict.pop("point_frame_ids", None)
            save_dict["point_cloud"] = clean_pts
            if clean_attrs and "confidence" in clean_attrs:
                save_dict["confidence"] = clean_attrs["confidence"]
            if clean_attrs and "point_frame_ids" in clean_attrs:
                save_dict["point_frame_ids"] = clean_attrs["point_frame_ids"]

            np.savez_compressed(cleaned_npz_path, **save_dict)
            print(f"[Metrics] Bereinigte Punktwolke gespeichert unter: {cleaned_npz_path}")

    # 2. Kameraschwerpunkte extrahieren (Translation aus SE(3))
    gt_positions = gt_poses_sub[:, :3, 3]
    pred_positions = pred_poses_sub[:, :3, 3]

    # 3. Trajektorien-Metriken berechnen. Any non-finite input pose invalidates both metrics.
    poses_finite = np.all(np.isfinite(gt_poses)) and np.all(np.isfinite(pred_poses))
    if poses_finite:
        ate_metrics = compute_ate(gt_positions, pred_positions, align=True, with_scale=True)
        pairwise_metrics = compute_pairwise_scale(gt_positions, pred_positions)
        rpe_metrics = compute_rpe(
            gt_poses_sub,
            pred_poses_sub,
            delta=1,
            orientation_gt_valid=orientation_gt_valid,
        )
    else:
        ate_metrics = {
            "ate_rmse": None,
            "ate_mean": None,
            "ate_median": None,
            "ate_std": None,
            "ate_min": None,
            "ate_max": None,
            "sim3_scale": None,
            "ate_valid": False,
        }
        pairwise_metrics = {
            "pairwise_scale": None,
            "pairwise_residual_rmse": None,
            "pairwise_mean_ratio": None,
            "pairwise_median_ratio": None,
            "pairwise_valid": False,
        }
        rpe_metrics = {
            "rpe_status": "UNAVAILABLE",
            "rpe_trans_rmse": None,
            "rpe_trans_mean": None,
            "rpe_rot_rmse_deg": None,
            "rpe_rot_mean_deg": None,
            "rpe_valid": False,
        }

    # 5. Alle Metriken zusammenführen
    metrics = {
        **ate_metrics,
        **pairwise_metrics,
        **rpe_metrics,
        **pc_metrics,
        "matched_frame_ids": matched_frame_ids,
        "num_evaluated_frames": len(matched_frame_ids),
    }

    # 6. JSON Export
    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        method_name = result_npz_path.stem.replace("_result", "")
        out_file = out_dir / f"{method_name}_eval.json"
        out_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[Metrics] Evaluierung gespeichert unter: {out_file}")

    return metrics


# ---------------------------------------------------------------------------
# Selbsttest / Synthetischer Funktionstest
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Teste Umeyama-Alignment & Metrics ===")
    
    # 1. Erzeuge eine synthetische Ground-Truth Trajektorie (Kreisbahn)
    t = np.linspace(0, 2 * np.pi, 20)
    gt_pos = np.stack([np.cos(t), np.sin(t), t * 0.1], axis=1)

    # 2. Transformiere sie mit bekannter Skalierung, Rotation und Rauschen
    s_true = 2.5
    R_true = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float) # 90 Grad Z-Rotation
    t_true = np.array([10.0, -5.0, 2.0])
    
    # Schaetzung = 1/s * R^T * (GT - t) + Rauschen
    pred_pos = (gt_pos - t_true) @ R_true / s_true
    pred_pos += np.random.normal(scale=0.01, size=pred_pos.shape) # Minimales Rauschen

    # 3. Teste ATE & Umeyama
    ate_results = compute_ate(gt_pos, pred_pos, align=True, with_scale=True)
    
    print(f"Errechnete Skalierung (Soll: ~{s_true}): {ate_results['sim3_scale']:.4f}")
    print(f"ATE RMSE: {ate_results['ate_rmse']:.6f} m")
    print(f"ATE Mean: {ate_results['ate_mean']:.6f} m")