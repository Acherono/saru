from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional, Any


SCHEMA_VERSION = "1.0"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def generate_evaluation_manifest_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"eval-{timestamp}-{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class EvaluationFrameRecord:
    frame_id: int
    image_path: str
    image_width: Optional[int]
    image_height: Optional[int]
    timestamp: Optional[float]
    timestamp_available: bool
    intrinsics_available: bool
    position_gt_available: bool
    orientation_gt_available: bool
    pose_gt_available: bool
    annotation_available: bool
    missing_information: tuple[str, ...]
    position_status: Optional[str] = None
    position_reason: Optional[str] = None
    timestamp_status: Optional[str] = None
    timestamp_reason: Optional[str] = None
    orientation_status: Optional[str] = None
    orientation_reason: Optional[str] = None
    calibration_status: Optional[str] = None
    calibration_reason: Optional[str] = None
    original_image_width: Optional[int] = None
    original_image_height: Optional[int] = None
    effective_image_width: Optional[int] = None
    effective_image_height: Optional[int] = None
    original_intrinsics: Optional[list[float] | list[list[float]]] = None
    effective_intrinsics: Optional[list[float] | list[list[float]]] = None
    distortion_coefficients: Optional[list[float]] = None


@dataclass
class EvaluationManifest:
    schema_version: str
    evaluation_manifest_id: str
    created_at: str
    dataset: str
    dataset_sequence_path: str
    selected_frame_ids: list[int]
    image_paths: list[str]
    frames: list[EvaluationFrameRecord]
    frame_selection_policy: dict[str, Any]
    missing_frames: list[dict[str, Any]]
    missing_ground_truth: dict[str, list[int]]
    intrinsics_available: bool
    ground_truth_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str) -> Path:
        manifest_path = Path(path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return manifest_path

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EvaluationManifest":
        if not isinstance(payload, dict):
            raise ValueError("Evaluation manifest JSON must contain an object.")

        schema_version = str(payload.get("schema_version", ""))
        if schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported evaluation manifest schema_version '{schema_version}'."
            )

        manifest_id = str(payload.get("evaluation_manifest_id", ""))
        if not manifest_id:
            raise ValueError("Evaluation manifest is missing evaluation_manifest_id.")

        frame_ids = payload.get("selected_frame_ids")
        if not isinstance(frame_ids, list):
            raise ValueError("selected_frame_ids must be a list.")
        if any(isinstance(frame_id, bool) or not isinstance(frame_id, int) for frame_id in frame_ids):
            raise ValueError("selected_frame_ids must contain integers.")
        if len(frame_ids) != len(set(frame_ids)):
            raise ValueError("selected_frame_ids must be unique.")

        image_paths = payload.get("image_paths")
        if not isinstance(image_paths, list) or not all(isinstance(path, str) for path in image_paths):
            raise ValueError("image_paths must be a list of strings.")
        if len(image_paths) != len(frame_ids):
            raise ValueError("image_paths length must match selected_frame_ids length.")

        raw_frames = payload.get("frames")
        if not isinstance(raw_frames, list) or len(raw_frames) != len(frame_ids):
            raise ValueError("frames length must match selected_frame_ids length.")

        frames: list[EvaluationFrameRecord] = []
        ordered_ids: list[int] = []
        for raw in raw_frames:
            if not isinstance(raw, dict):
                raise ValueError("Each evaluation frame entry must be an object.")
            frame_id = raw.get("frame_id")
            if isinstance(frame_id, bool) or not isinstance(frame_id, int):
                raise ValueError("Evaluation frame frame_id must be an integer.")
            ordered_ids.append(frame_id)
            missing_information = raw.get("missing_information", [])
            if not isinstance(missing_information, list):
                raise ValueError("missing_information must be a list.")
            frames.append(EvaluationFrameRecord(
                frame_id=frame_id,
                image_path=str(raw.get("image_path", "")),
                image_width=raw.get("image_width"),
                image_height=raw.get("image_height"),
                timestamp=raw.get("timestamp"),
                timestamp_available=bool(raw.get("timestamp_available", False)),
                intrinsics_available=bool(raw.get("intrinsics_available", False)),
                position_gt_available=bool(raw.get("position_gt_available", False)),
                orientation_gt_available=bool(raw.get("orientation_gt_available", False)),
                pose_gt_available=bool(raw.get("pose_gt_available", False)),
                annotation_available=bool(raw.get("annotation_available", False)),
                missing_information=tuple(str(item) for item in missing_information),
                position_status=raw.get("position_status"),
                position_reason=raw.get("position_reason"),
                timestamp_status=raw.get("timestamp_status"),
                timestamp_reason=raw.get("timestamp_reason"),
                orientation_status=raw.get("orientation_status", "UNAVAILABLE"),
                orientation_reason=raw.get("orientation_reason"),
                calibration_status=raw.get("calibration_status"),
                calibration_reason=raw.get("calibration_reason"),
                original_image_width=raw.get("original_image_width"),
                original_image_height=raw.get("original_image_height"),
                effective_image_width=raw.get("effective_image_width"),
                effective_image_height=raw.get("effective_image_height"),
                original_intrinsics=raw.get("original_intrinsics"),
                effective_intrinsics=raw.get("effective_intrinsics"),
                distortion_coefficients=raw.get("distortion_coefficients"),
            ))

        if ordered_ids != frame_ids:
            raise ValueError("frames and selected_frame_ids are not in the same order.")

        missing_ground_truth = payload.get("missing_ground_truth")
        if not isinstance(missing_ground_truth, dict):
            raise ValueError("missing_ground_truth must be an object.")

        return cls(
            schema_version=schema_version,
            evaluation_manifest_id=manifest_id,
            created_at=str(payload.get("created_at", "")),
            dataset=str(payload.get("dataset", "")),
            dataset_sequence_path=str(payload.get("dataset_sequence_path", "")),
            selected_frame_ids=frame_ids,
            image_paths=image_paths,
            frames=frames,
            frame_selection_policy=dict(payload.get("frame_selection_policy") or {}),
            missing_frames=list(payload.get("missing_frames") or []),
            missing_ground_truth={
                str(key): list(value) if isinstance(value, list) else []
                for key, value in missing_ground_truth.items()
            },
            intrinsics_available=bool(payload.get("intrinsics_available", False)),
            ground_truth_summary=dict(payload.get("ground_truth_summary") or {}),
        )

    @classmethod
    def load(cls, path: Path | str) -> "EvaluationManifest":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


def _validate_frame_ids(frame_ids: Iterable[int]) -> list[int]:
    normalized: list[int] = []
    for frame_id in frame_ids:
        if isinstance(frame_id, bool) or not isinstance(frame_id, int):
            raise ValueError("Frame IDs must be integers.")
        normalized.append(frame_id)
    if len(normalized) != len(set(normalized)):
        raise ValueError("Selected frame IDs must be unique.")
    return normalized


def select_evaluation_samples(
    loader,
    *,
    max_frames: Optional[int] = None,
    target_size: Optional[tuple[int, int]] = None,
    requested_frame_ids: Optional[list[int]] = None,
):
    if max_frames is not None:
        if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 0:
            raise ValueError("max_frames must be a non-negative integer or None.")

    if requested_frame_ids is not None:
        requested = _validate_frame_ids(requested_frame_ids)
        if max_frames is not None:
            raise ValueError("requested_frame_ids and max_frames cannot be used together.")
    else:
        requested = None

    samples = loader.get_sequence(max_frames=None, target_size=target_size)

    missing_files: list[dict[str, Any]] = []
    for sample in samples:
        if not Path(sample.image_path).is_file():
            missing_files.append({
                "frame_id": sample.frame_id,
                "image_path": str(sample.image_path),
                "reason": "image file does not exist",
            })
    if missing_files:
        raise FileNotFoundError(
            f"Missing evaluation image files: {missing_files}"
        )

    ids = [sample.frame_id for sample in samples]
    _validate_frame_ids(ids)

    if requested is not None:
        sample_by_id = {sample.frame_id: sample for sample in samples}
        missing_ids = [frame_id for frame_id in requested if frame_id not in sample_by_id]
        if missing_ids:
            raise ValueError(
                f"Requested frame IDs are unavailable: {missing_ids}."
            )
        selected = [sample_by_id[frame_id] for frame_id in requested]
    else:
        selected = list(samples[:max_frames]) if max_frames is not None else list(samples)

    selected_ids = [sample.frame_id for sample in selected]
    _validate_frame_ids(selected_ids)
    return selected


def validate_evaluation_manifest_samples(
    manifest: EvaluationManifest,
    *,
    dataset: str,
    sequence_path: Path | str,
    samples: list,
) -> None:
    if manifest.dataset != dataset:
        raise ValueError(
            f"Evaluation manifest dataset '{manifest.dataset}' does not match run dataset '{dataset}'."
        )

    manifest_sequence = Path(manifest.dataset_sequence_path).resolve()
    run_sequence = Path(sequence_path).resolve()
    if manifest_sequence != run_sequence:
        raise ValueError(
            f"Evaluation manifest sequence '{manifest_sequence}' does not match run sequence '{run_sequence}'."
        )

    sample_ids = [int(sample.frame_id) for sample in samples]
    if any(isinstance(sample.frame_id, bool) or not isinstance(sample.frame_id, int) for sample in samples):
        raise ValueError("Supplied sample frame IDs must be integers.")
    if len(sample_ids) != len(set(sample_ids)):
        duplicates = sorted(
            frame_id for frame_id in set(sample_ids)
            if sample_ids.count(frame_id) > 1
        )
        raise ValueError(
            f"Supplied samples contain duplicate frame IDs: {duplicates}."
        )

    if sample_ids != manifest.selected_frame_ids:
        missing = [frame_id for frame_id in manifest.selected_frame_ids if frame_id not in sample_ids]
        unexpected = [frame_id for frame_id in sample_ids if frame_id not in manifest.selected_frame_ids]
        reordered = (
            missing == []
            and unexpected == []
            and set(sample_ids) == set(manifest.selected_frame_ids)
        )
        reason = "order differs from the canonical manifest" if reordered else "IDs differ from the canonical manifest"
        raise ValueError(
            f"Supplied samples {reason}: missing={missing}, unexpected={unexpected}, "
            f"actual={sample_ids}, canonical={manifest.selected_frame_ids}."
        )

    if len(samples) != len(manifest.image_paths):
        raise ValueError(
            f"Supplied sample count ({len(samples)}) differs from evaluation manifest image count ({len(manifest.image_paths)})."
        )

    for sample, manifest_image_path in zip(samples, manifest.image_paths):
        if Path(sample.image_path).resolve() != Path(manifest_image_path).resolve():
            raise ValueError(
                f"Supplied image path '{sample.image_path}' differs from canonical manifest path "
                f"'{manifest_image_path}' for frame {sample.frame_id}."
            )


def create_evaluation_manifest(
    *,
    dataset: str,
    dataset_sequence_path: Path | str,
    samples: list,
    frame_selection_policy: dict[str, Any],
) -> EvaluationManifest:
    frame_ids: list[int] = []
    image_paths: list[str] = []
    frame_records: list[EvaluationFrameRecord] = []
    missing_position: list[int] = []
    missing_orientation: list[int] = []
    missing_pose: list[int] = []
    missing_timestamp: list[int] = []

    intrinsics_available = True

    for sample in samples:
        frame_id = int(sample.frame_id)
        frame_ids.append(frame_id)
        image_path = str(sample.image_path)
        image_paths.append(image_path)

        if not Path(sample.image_path).is_file():
            raise FileNotFoundError(
                f"Missing evaluation image file for frame {frame_id}: {sample.image_path}"
            )

        image = getattr(sample, "image", None)
        if image is not None:
            height, width = int(image.shape[0]), int(image.shape[1])
        else:
            height, width = None, None

        timestamp = getattr(sample, "timestamp", None)
        timestamp_available = bool(getattr(sample, "timestamp_available", timestamp is not None))
        intrinsics_available_for_frame = getattr(sample, "intrinsics", None) is not None
        intrinsics_available = intrinsics_available and intrinsics_available_for_frame

        position_available = bool(
            getattr(sample, "position_gt_valid", False)
            and getattr(sample, "position_gt", None) is not None
        )
        orientation_available = bool(
            getattr(sample, "orientation_gt_valid", False)
            and getattr(sample, "pose_gt", None) is not None
        )
        pose_available = bool(getattr(sample, "pose_gt", None) is not None)
        annotation_available = getattr(sample, "annotations", None) is not None

        missing_information: list[str] = []
        if not timestamp_available:
            missing_information.append("timestamp")
            missing_timestamp.append(frame_id)
        if not intrinsics_available_for_frame:
            missing_information.append("intrinsics")
        if not position_available:
            missing_information.append("position_ground_truth")
            missing_position.append(frame_id)
        if not orientation_available:
            missing_information.append("orientation_ground_truth")
            missing_orientation.append(frame_id)
        if not pose_available:
            missing_pose.append(frame_id)

        calibration = getattr(sample, "calibration", None)
        original_intrinsics = getattr(calibration, "original_intrinsics", None) if calibration is not None else None
        effective_intrinsics = getattr(calibration, "effective_intrinsics", None) if calibration is not None else None
        distortion_coefficients = getattr(calibration, "distortion_coefficients", None) if calibration is not None else None

        frame_records.append(EvaluationFrameRecord(
            frame_id=frame_id,
            image_path=image_path,
            image_width=width,
            image_height=height,
            timestamp=float(timestamp) if timestamp is not None else None,
            timestamp_available=timestamp_available,
            intrinsics_available=intrinsics_available_for_frame,
            position_gt_available=position_available,
            orientation_gt_available=orientation_available,
            pose_gt_available=pose_available,
            annotation_available=annotation_available,
            missing_information=tuple(missing_information),
            position_status=getattr(sample, "position_gt_status", "AVAILABLE" if position_available else "UNAVAILABLE"),
            position_reason=getattr(sample, "position_gt_reason", None),
            timestamp_status=getattr(sample, "timestamp_status", "AVAILABLE" if timestamp_available else "UNAVAILABLE"),
            timestamp_reason=getattr(sample, "timestamp_reason", None),
            orientation_status="AVAILABLE" if orientation_available else "UNAVAILABLE",
            orientation_reason=(None if orientation_available else "Euler convention and camera reference frame are unresolved"),
            calibration_status=getattr(sample, "calibration_status", None),
            calibration_reason=getattr(sample, "calibration_reason", None),
            original_image_width=getattr(sample, "original_image_width", None),
            original_image_height=getattr(sample, "original_image_height", None),
            effective_image_width=getattr(sample, "effective_image_width", None),
            effective_image_height=getattr(sample, "effective_image_height", None),
            original_intrinsics=(original_intrinsics.tolist() if original_intrinsics is not None else None),
            effective_intrinsics=(effective_intrinsics.tolist() if effective_intrinsics is not None else None),
            distortion_coefficients=(distortion_coefficients.tolist() if distortion_coefficients is not None else None),
        ))

    frame_ids = _validate_frame_ids(frame_ids)

    if dataset == "zurich_mav":
        for frame_record in frame_records:
            if frame_record.orientation_gt_available:
                raise ValueError(
                    "Zurich MAV orientation ground truth must remain unavailable."
                )
    if dataset == "auair":
        if any(frame.pose_gt_available for frame in frame_records):
            raise ValueError(
                "AU-AIR pose ground truth must remain unavailable until verified pose GT is added."
            )

    position_count = sum(frame.position_gt_available for frame in frame_records)
    orientation_count = sum(frame.orientation_gt_available for frame in frame_records)

    if dataset == "zurich_mav":
        timestamp_anomalies = {
            "duplicate_ids": getattr(samples[0], "timestamp_duplicate_ids", []) if samples else [],
            "duplicate_conflicts": getattr(samples[0], "timestamp_duplicate_conflicts", []) if samples else [],
            "regression_rows": getattr(samples[0], "timestamp_regression_rows", []) if samples else [],
        }
        calibration = getattr(samples[0], "calibration", None) if samples else None
        calibration_summary = {
            "status": getattr(calibration, "status", "UNAVAILABLE"),
            "source": getattr(calibration, "source", None),
            "width": getattr(calibration, "width", None),
            "height": getattr(calibration, "height", None),
            "intrinsics_available": getattr(calibration, "intrinsics", None) is not None,
            "distortion_coefficients_available": getattr(calibration, "distortion_coefficients", None) is not None,
            "original_intrinsics": (
                getattr(calibration, "original_intrinsics", None).tolist()
                if getattr(calibration, "original_intrinsics", None) is not None
                else None
            ),
            "effective_intrinsics": (
                getattr(calibration, "effective_intrinsics", None).tolist()
                if getattr(calibration, "effective_intrinsics", None) is not None
                else None
            ),
            "original_width": getattr(calibration, "original_width", None),
            "original_height": getattr(calibration, "original_height", None),
            "effective_width": getattr(calibration, "effective_width", None),
            "effective_height": getattr(calibration, "effective_height", None),
            "scale_x": getattr(calibration, "scale_x", None),
            "scale_y": getattr(calibration, "scale_y", None),
            "transformation": getattr(calibration, "transformation", "NONE"),
            "distortion_coefficients": (
                getattr(calibration, "distortion_coefficients", None).tolist()
                if getattr(calibration, "distortion_coefficients", None) is not None
                else None
            ),
            "distortion_application": "NOT_APPLIED: coefficient ordering is not authoritatively verified",
        }
        selected_count = len(frame_records)
        ground_truth_summary = {
            "position_available_frame_count": position_count,
            "position_missing_frame_count": selected_count - position_count,
            "orientation_available_frame_count": orientation_count,
            "pose_metrics_available": False,
            "orientation_rpe_available": False,
            "dataset_pose_gt_verified": False,
            "sparse_gt_coverage": f"{position_count}/{selected_count}",
            "timestamp_units_epoch": "UNKNOWN",
            "timestamp_anomalies": timestamp_anomalies,
            "position_coordinate_system": "WGS 84 / UTM zone 32N per dataset documentation",
            "vertical_datum": "UNVERIFIED",
            "camera_reference_point": "UNVERIFIED",
            "metric_scope": "POSITION_ONLY",
            "scientific_limitations": [
                "Exact optical-center/reference-point semantics are unverified.",
                "Vertical datum and vertical reference are unverified.",
                "Raw Euler fields cannot generate verified orientations.",
                "Six source timestamp regressions were preserved and not repaired.",
            ],
            "calibration": calibration_summary,
        }
    else:
        ground_truth_summary = {
            "position_available_frame_count": position_count,
            "orientation_available_frame_count": orientation_count,
            "pose_metrics_available": False,
            "orientation_rpe_available": False,
            "dataset_pose_gt_verified": False,
        }

    return EvaluationManifest(
        schema_version=SCHEMA_VERSION,
        evaluation_manifest_id=generate_evaluation_manifest_id(),
        created_at=utc_now(),
        dataset=dataset,
        dataset_sequence_path=str(Path(dataset_sequence_path)),
        selected_frame_ids=frame_ids,
        image_paths=image_paths,
        frames=frame_records,
        frame_selection_policy=dict(frame_selection_policy),
        missing_frames=[],
        missing_ground_truth={
            "position": missing_position,
            "orientation": missing_orientation,
            "pose": missing_pose,
            "timestamp": missing_timestamp,
        },
        intrinsics_available=bool(intrinsics_available and frame_records),
        ground_truth_summary=ground_truth_summary,
    )
