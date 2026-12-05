from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np


SCHEMA_VERSION = "1.0"
VALID_STATUSES = {"AVAILABLE", "UNAVAILABLE", "INVALID", "NOT_APPLICABLE"}


@dataclass(frozen=True)
class MetricValidity:
    metric_name: str
    status: str
    value: Optional[float]
    unit: Optional[str]
    valid_samples: int
    required_minimum_samples: int
    reason: Optional[str]

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(
                f"Unsupported metric status '{self.status}'."
            )
        if self.status == "AVAILABLE" and self.value is None:
            raise ValueError("AVAILABLE metrics must provide a numeric value.")
        if self.status != "AVAILABLE" and self.value is not None:
            raise ValueError("Unavailable, invalid, and not-applicable metrics must not contain numeric values.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MetricValidity":
        if not isinstance(payload, dict):
            raise ValueError("Metric validity JSON must contain an object.")
        return cls(
            metric_name=str(payload.get("metric_name", "")),
            status=str(payload.get("status", "")),
            value=payload.get("value"),
            unit=payload.get("unit"),
            valid_samples=int(payload.get("valid_samples", 0)),
            required_minimum_samples=int(payload.get("required_minimum_samples", 0)),
            reason=payload.get("reason"),
        )


def compute_point_cloud_statistics(
    point_cloud: Optional[np.ndarray],
    confidence: Optional[np.ndarray] = None,
    point_frame_ids: Optional[np.ndarray] = None,
    *,
    retained_point_count: Optional[int] = None,
    sor_configuration: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    if point_cloud is None:
        return {
            "schema_version": SCHEMA_VERSION,
            "original_point_count": 0,
            "finite_point_count": 0,
            "retained_point_count": 0,
            "confidence_count": 0,
            "confidence": None,
            "points_per_frame": {},
            "sor_configuration": sor_configuration,
            "retained_point_ratio": None,
        }

    points = np.asarray(point_cloud)
    if points.ndim != 2 or points.shape[1:] != (3,) :
        raise ValueError(
            f"Point cloud must have shape (N, 3), got {points.shape}."
        )
    if not np.issubdtype(points.dtype, np.number):
        raise ValueError(
            f"Point cloud must contain numeric values, got dtype {points.dtype}."
        )

    finite_mask = np.all(np.isfinite(points), axis=1)
    original_count = int(points.shape[0])
    finite_count = int(np.count_nonzero(finite_mask))

    if retained_point_count is None:
        retained_count = finite_count
    else:
        retained_count = int(retained_point_count)
        if retained_count < 0 or retained_count > original_count:
            raise ValueError("retained_point_count must be between zero and original_point_count.")

    confidence_stats: Optional[dict[str, Any]] = None
    if confidence is not None:
        conf = np.asarray(confidence)
        if conf.ndim != 1:
            raise ValueError(
                f"Confidence must be one-dimensional, got {conf.shape}."
            )
        if len(conf) != original_count:
            raise ValueError(
                f"Confidence count ({len(conf)}) must match point count ({original_count})."
            )
        if not np.issubdtype(conf.dtype, np.number):
            raise ValueError(
                f"Confidence must contain numeric values, got dtype {conf.dtype}."
            )
        if not np.all(np.isfinite(conf)):
            raise ValueError("Confidence contains NaN or Inf values.")
        confidence_stats = {
            "count": int(len(conf)),
            "minimum": float(np.min(conf)) if len(conf) else None,
            "maximum": float(np.max(conf)) if len(conf) else None,
            "mean": float(np.mean(conf)) if len(conf) else None,
            "standard_deviation": float(np.std(conf)) if len(conf) else None,
        }

    points_per_frame: dict[str, int] = {}
    if point_frame_ids is not None:
        ids = np.asarray(point_frame_ids)
        if ids.ndim != 1:
            raise ValueError(
                f"point_frame_ids must be one-dimensional, got {ids.shape}."
            )
        if len(ids) != original_count:
            raise ValueError(
                f"point_frame_ids count ({len(ids)}) must match point count ({original_count})."
            )
        if np.issubdtype(ids.dtype, np.bool_) or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("point_frame_ids must contain integer identifiers.")
        for frame_id in sorted(int(value) for value in np.unique(ids)):
            points_per_frame[str(frame_id)] = int(np.count_nonzero(ids == frame_id))

    return {
        "schema_version": SCHEMA_VERSION,
        "original_point_count": original_count,
        "finite_point_count": finite_count,
        "retained_point_count": retained_count,
        "confidence_count": 0 if confidence_stats is None else confidence_stats["count"],
        "confidence": confidence_stats,
        "points_per_frame": points_per_frame,
        "sor_configuration": sor_configuration,
        "retained_point_ratio": (
            float(retained_count / original_count)
            if original_count > 0
            else None
        ),
    }


def metric_available(
    metric_name: str,
    value: float,
    unit: str,
    valid_samples: int,
    required_minimum_samples: int,
) -> MetricValidity:
    if valid_samples < required_minimum_samples:
        return MetricValidity(
            metric_name=metric_name,
            status="INVALID",
            value=None,
            unit=unit,
            valid_samples=valid_samples,
            required_minimum_samples=required_minimum_samples,
            reason=f"Requires at least {required_minimum_samples} valid samples; received {valid_samples}.",
        )
    return MetricValidity(
        metric_name=metric_name,
        status="AVAILABLE",
        value=float(value),
        unit=unit,
        valid_samples=valid_samples,
        required_minimum_samples=required_minimum_samples,
        reason=None,
    )


def metric_unavailable(
    metric_name: str,
    reason: str,
    *,
    unit: Optional[str] = None,
    valid_samples: int = 0,
    required_minimum_samples: int = 0,
) -> MetricValidity:
    return MetricValidity(
        metric_name=metric_name,
        status="UNAVAILABLE",
        value=None,
        unit=unit,
        valid_samples=valid_samples,
        required_minimum_samples=required_minimum_samples,
        reason=reason,
    )


def metric_not_applicable(
    metric_name: str,
    reason: str,
    *,
    unit: Optional[str] = None,
    required_minimum_samples: int = 0,
) -> MetricValidity:
    return MetricValidity(
        metric_name=metric_name,
        status="NOT_APPLICABLE",
        value=None,
        unit=unit,
        valid_samples=0,
        required_minimum_samples=required_minimum_samples,
        reason=reason,
    )


def metric_invalid(
    metric_name: str,
    reason: str,
    *,
    unit: Optional[str] = None,
    valid_samples: int = 0,
    required_minimum_samples: int = 0,
) -> MetricValidity:
    return MetricValidity(
        metric_name=metric_name,
        status="INVALID",
        value=None,
        unit=unit,
        valid_samples=valid_samples,
        required_minimum_samples=required_minimum_samples,
        reason=reason,
    )


def metric_set_to_dict(metrics: dict[str, MetricValidity]) -> dict[str, Any]:
    return {
        name: metric.to_dict()
        for name, metric in metrics.items()
    }


def metric_set_from_json(payload: dict[str, Any]) -> dict[str, MetricValidity]:
    if not isinstance(payload, dict):
        raise ValueError("Metric set JSON must contain an object.")
    return {
        name: MetricValidity.from_dict(metric_payload)
        for name, metric_payload in payload.items()
    }


def render_metric_markdown(metric: MetricValidity) -> str:
    if metric.status == "AVAILABLE":
        unit = f" {metric.unit}" if metric.unit else ""
        value = f"{metric.value:.6g}" if metric.value is not None else "N/A"
        return f"{value}{unit}"
    return f"{metric.status}: {metric.reason or 'No reason provided'}"


def generate_scientific_markdown_table(records: list[dict[str, Any]]) -> str:
    lines = [
        "# Benchmark Ergebnisse: 3D-Rekonstruktion & Pose Estimation",
        "",
        "| Experiment | Evaluation | Datensatz | Modell | Status | ATE | RPE Translation | RPE Rotation | Punkte (valid/total) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |",
    ]

    for record in records:
        metrics = record.get("metric_validity") or {}
        ate = metrics.get("ATE")
        rpe_trans = metrics.get("RPE_translation")
        rpe_rot = metrics.get("RPE_rotation")

        ate_text = (
            render_metric_markdown(MetricValidity.from_dict(ate))
            if isinstance(ate, dict)
            else "UNAVAILABLE: No metric validity metadata"
        )
        rpe_trans_text = (
            render_metric_markdown(MetricValidity.from_dict(rpe_trans))
            if isinstance(rpe_trans, dict)
            else "UNAVAILABLE: No metric validity metadata"
        )
        rpe_rot_text = (
            render_metric_markdown(MetricValidity.from_dict(rpe_rot))
            if isinstance(rpe_rot, dict)
            else "UNAVAILABLE: No metric validity metadata"
        )

        pc = record.get("point_cloud_statistics") or {}
        pc_text = (
            f"{pc.get('finite_point_count', 0)}/{pc.get('original_point_count', 0)}"
            if pc
            else "N/A"
        )

        lines.append(
            "| " + " | ".join([
                str(record.get("run_id") or "N/A"),
                str(record.get("evaluation_manifest_id") or "N/A"),
                str(record.get("dataset") or "N/A"),
                str(record.get("model") or "N/A"),
                str(record.get("status") or "N/A"),
                ate_text,
                rpe_trans_text,
                rpe_rot_text,
                pc_text,
            ]) + " |"
        )

    zurich_records = [record for record in records if record.get("dataset") == "zurich_mav"]
    if zurich_records:
        coverage = zurich_records[0].get("sparse_position_coverage") or {}
        available = coverage.get("position_available")
        missing = coverage.get("position_missing")
        total = coverage.get("total_frames")
        lines.extend([
            "",
            "## Zurich MAV Scientific Context",
            "",
            f"- Sparse position coverage: {available}/{total}",
            f"- Missing position GT: {missing}/{total}",
            "- Orientation GT unavailable",
            "- Position-only metric scope; these are not full 6-DoF pose ATE or RPE",
            "- Timestamp units and epoch: unknown",
            "- Vertical datum and exact camera reference point: unverified",
        ])

        metric_lines: list[str] = []
        for record in zurich_records:
            position_metrics = record.get("position_metrics") or {}
            for key, metric in position_metrics.items():
                if not isinstance(metric, dict):
                    continue
                name = metric.get("metric_name", key)
                status = metric.get("availability_status", "UNKNOWN")
                alignment = metric.get("alignment_method", "None")
                matched_count = metric.get("matched_position_count", 0)
                scale_direction = metric.get("scale_direction")
                reason = metric.get("invalid_reason")
                limitations = metric.get("scientific_limitations") or []
                metric_lines.append(f"- {name}: {status}; matched positions={matched_count}; alignment={alignment}")
                if scale_direction:
                    metric_lines.append(f"  - Scale direction: {scale_direction}")
                if reason:
                    metric_lines.append(f"  - Reason: {reason}")
                for limitation in limitations:
                    metric_lines.append(f"  - Limitation: {limitation}")
        if metric_lines:
            lines.extend(["", "## Position Metrics", ""] + metric_lines)

    return "\n".join(lines)
