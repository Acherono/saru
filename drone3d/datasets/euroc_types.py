from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping, Optional, Tuple

import numpy as np

from ..geometry.projection import validate_intrinsics
from ..geometry.transforms import SE3, validate_finite_array, validate_homogeneous_transform
from ..geometry.validation import normalize_quaternion, quaternion_to_rotation_matrix


def _readonly_copy(value: np.ndarray, *, shape: Tuple[int, ...], name: str) -> np.ndarray:
    array = validate_finite_array(value, name=name)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}.")
    copied = np.array(array, dtype=np.float64, copy=True)
    copied.setflags(write=False)
    return copied


def _readonly_optional_copy(value: Optional[np.ndarray], *, shape: Tuple[int, ...], name: str) -> Optional[np.ndarray]:
    if value is None:
        return None
    return _readonly_copy(value, shape=shape, name=name)


def asl_quaternion_to_saru_wxyz(source_quaternion_wxyz: np.ndarray) -> np.ndarray:
    """Convert an ASL EuRoC scalar-first quaternion to SARU's Hamilton convention.

    The returned quaternion produces the same rotation matrix under SARU's
    generic geometry conversion. The source array is not modified; this
    conversion does not assign a physical frame or resolve S versus B.
    """
    normalized = normalize_quaternion(source_quaternion_wxyz, ordering="wxyz")
    converted = np.array(normalized, dtype=np.float64, copy=True)
    converted[1:] *= -1.0
    converted.setflags(write=False)
    return converted


@dataclass(frozen=True)
class EuRoCTimestampMetadata:
    raw_token: str
    parsed_ns: Optional[int]
    source_row: int
    parse_status: str
    integrity_flags: tuple[str, ...] = ()
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.raw_token, str):
            raise ValueError("raw_token must be a string.")
        if not isinstance(self.source_row, int) or isinstance(self.source_row, bool) or self.source_row < 0:
            raise ValueError("source_row must be a non-negative integer.")
        if self.parse_status not in {"VALID", "INVALID_SYNTAX", "INVALID_NEGATIVE", "MISSING"}:
            raise ValueError(f"Unsupported parse_status '{self.parse_status}'.")
        if self.parse_status == "VALID" and self.parsed_ns is None:
            raise ValueError("VALID timestamp metadata requires parsed_ns.")
        if self.parse_status != "VALID" and self.parsed_ns is not None:
            raise ValueError("Invalid or missing timestamps must not have parsed_ns.")
        if self.parsed_ns is not None:
            if isinstance(self.parsed_ns, bool) or not isinstance(self.parsed_ns, int):
                raise ValueError("parsed_ns must be an integer or None.")
            if self.parsed_ns < 0:
                raise ValueError("parsed_ns must be non-negative.")
        allowed_flags = {"DUPLICATE", "NON_MONOTONIC", "INVALID_INTERVAL"}
        flags = tuple(str(flag) for flag in self.integrity_flags)
        if any(flag not in allowed_flags for flag in flags):
            raise ValueError("Unexpected timestamp integrity flag.")
        if len(flags) != len(set(flags)):
            raise ValueError("Timestamp integrity flags must be unique.")
        object.__setattr__(self, "integrity_flags", flags)


@dataclass(frozen=True)
class EuRoCSourceRow:
    stream_name: str
    source_row: int

    def __post_init__(self) -> None:
        if not self.stream_name:
            raise ValueError("stream_name must not be empty.")
        if isinstance(self.source_row, bool) or not isinstance(self.source_row, int) or self.source_row < 0:
            raise ValueError("source_row must be a non-negative integer.")


@dataclass(frozen=True)
class EuRoCSequenceMetadata:
    name: str
    group: str
    archive_path: Path
    archive_format: str
    bag_path: Optional[Path] = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Sequence name must not be empty.")
        if not self.group:
            raise ValueError("Sequence group must not be empty.")
        if not isinstance(self.archive_path, Path):
            raise ValueError("archive_path must be a pathlib.Path.")
        if not isinstance(self.archive_format, str) or not self.archive_format:
            raise ValueError("archive_format must not be empty.")
        if self.bag_path is not None and not isinstance(self.bag_path, Path):
            raise ValueError("bag_path must be a pathlib.Path or None.")


@dataclass(frozen=True)
class EuRoCCameraCalibration:
    camera_name: str
    original_intrinsics: np.ndarray
    effective_intrinsics: Optional[np.ndarray]
    distortion_coefficients: np.ndarray
    distortion_model: str
    original_width: int
    original_height: int
    effective_width: Optional[int]
    effective_height: Optional[int]
    extrinsic_body_from_camera: Optional[np.ndarray]
    source: str
    status: str
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        original = np.array(validate_intrinsics(np.asarray(self.original_intrinsics)), dtype=np.float64, copy=True)
        original.setflags(write=False)
        object.__setattr__(self, "original_intrinsics", original)

        effective = None if self.effective_intrinsics is None else np.asarray(self.effective_intrinsics)
        if effective is not None:
            effective = np.array(validate_intrinsics(effective), dtype=np.float64, copy=True)
            effective.setflags(write=False)
        object.__setattr__(self, "effective_intrinsics", effective)

        distortion = _readonly_copy(self.distortion_coefficients, shape=(4,), name="distortion_coefficients")
        object.__setattr__(self, "distortion_coefficients", distortion)
        if self.distortion_model != "radial-tangential":
            raise ValueError("distortion_model must be 'radial-tangential'.")
        for name, value in (("original_width", self.original_width), ("original_height", self.original_height)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if original[0, 2] < 0 or original[0, 2] >= self.original_width:
            raise ValueError("original intrinsic principal point cx is outside original image dimensions.")
        if original[1, 2] < 0 or original[1, 2] >= self.original_height:
            raise ValueError("original intrinsic principal point cy is outside original image dimensions.")
        for name, value in (("effective_width", self.effective_width), ("effective_height", self.effective_height)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None.")
        if effective is not None:
            if self.effective_width is None or self.effective_height is None:
                raise ValueError("effective_intrinsics require effective_width and effective_height.")
            if effective[0, 2] < 0 or effective[0, 2] >= self.effective_width:
                raise ValueError("effective intrinsic principal point cx is outside effective image dimensions.")
            if effective[1, 2] < 0 or effective[1, 2] >= self.effective_height:
                raise ValueError("effective intrinsic principal point cy is outside effective image dimensions.")
        if (self.effective_width is None) != (self.effective_height is None):
            raise ValueError("effective_width and effective_height must be provided together or both be None.")
        if self.effective_intrinsics is not None:
            if self.effective_width is None or self.effective_height is None:
                raise ValueError("effective_intrinsics require effective_width and effective_height.")
        if self.effective_intrinsics is None:
            if self.effective_width is not None or self.effective_height is not None:
                raise ValueError("effective dimensions require effective_intrinsics.")
        extrinsic = None if self.extrinsic_body_from_camera is None else validate_homogeneous_transform(self.extrinsic_body_from_camera, name="extrinsic_body_from_camera")
        if extrinsic is not None:
            extrinsic = np.array(extrinsic, dtype=np.float64, copy=True)
            extrinsic.setflags(write=False)
        object.__setattr__(self, "extrinsic_body_from_camera", extrinsic)
        if self.status not in {"AVAILABLE", "INVALID", "UNAVAILABLE", "INCOMPATIBLE"}:
            raise ValueError(f"Unsupported calibration status '{self.status}'.")


@dataclass(frozen=True)
class EuRoCSensorExtrinsic:
    source_frame: str
    destination_frame: str
    transform_destination_from_source: Optional[np.ndarray]
    source: str
    status: str
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.source_frame or not self.destination_frame:
            raise ValueError("source_frame and destination_frame must not be empty.")
        if self.status == "AVAILABLE":
            if self.transform_destination_from_source is None:
                raise ValueError("Available sensor extrinsics require transform_destination_from_source.")
            matrix = validate_homogeneous_transform(self.transform_destination_from_source, name="transform_destination_from_source")
            matrix = np.array(matrix, dtype=np.float64, copy=True)
            matrix.setflags(write=False)
        else:
            matrix = None
        object.__setattr__(self, "transform_destination_from_source", matrix)
        if self.status not in {"AVAILABLE", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported sensor extrinsic status '{self.status}'.")


@dataclass(frozen=True)
class EuRoCIMUSample:
    timestamp: EuRoCTimestampMetadata
    source_index: int
    angular_velocity_rad_s: Optional[np.ndarray]
    acceleration_m_s2: Optional[np.ndarray]
    status: str
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.source_index, bool) or not isinstance(self.source_index, int) or self.source_index < 0:
            raise ValueError("source_index must be a non-negative integer.")
        angular = _readonly_optional_copy(self.angular_velocity_rad_s, shape=(3,), name="angular_velocity_rad_s")
        acceleration = _readonly_optional_copy(self.acceleration_m_s2, shape=(3,), name="acceleration_m_s2")
        object.__setattr__(self, "angular_velocity_rad_s", angular)
        object.__setattr__(self, "acceleration_m_s2", acceleration)
        if self.status not in {"VALID", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported IMU sample status '{self.status}'.")


@dataclass(frozen=True)
class EuRoCIMUCalibration:
    extrinsic_body_from_imu: EuRoCSensorExtrinsic
    nominal_frequency_hz: float
    gyroscope_noise_parameters: Optional[Mapping[str, float]]
    accelerometer_noise_parameters: Optional[Mapping[str, float]]
    source: str
    status: str

    def __post_init__(self) -> None:
        if not np.isfinite(self.nominal_frequency_hz) or self.nominal_frequency_hz <= 0:
            raise ValueError("nominal_frequency_hz must be finite and positive.")

        allowed_gyro = {"gyroscope_noise_density", "gyroscope_random_walk"}
        allowed_accel = {"accelerometer_noise_density", "accelerometer_random_walk"}

        def immutable_parameters(parameters: Optional[Mapping[str, float]], allowed: set[str], name: str) -> Optional[Mapping[str, float]]:
            if parameters is None:
                return None
            if not isinstance(parameters, Mapping):
                raise ValueError(f"{name} must be a mapping or None.")
            validated: dict[str, float] = {}
            for parameter_name, value in parameters.items():
                if parameter_name not in allowed:
                    raise ValueError(f"Unsupported {name} parameter '{parameter_name}'.")
                if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                    raise ValueError(f"{name} values must be finite numbers.")
                numeric = float(value)
                if not np.isfinite(numeric) or numeric < 0:
                    raise ValueError(f"{name} values must be finite and non-negative.")
                validated[str(parameter_name)] = numeric
            return MappingProxyType(validated)

        gyro = immutable_parameters(self.gyroscope_noise_parameters, allowed_gyro, "gyroscope_noise_parameters")
        accel = immutable_parameters(self.accelerometer_noise_parameters, allowed_accel, "accelerometer_noise_parameters")
        object.__setattr__(self, "gyroscope_noise_parameters", gyro)
        object.__setattr__(self, "accelerometer_noise_parameters", accel)

        if self.status not in {"AVAILABLE", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported IMU calibration status '{self.status}'.")


@dataclass(frozen=True)
class EuRoCSourcePose:
    """Ground-truth pose preserved in source frame S, without a body mapping.

    Array inputs are defensively copied and marked read-only, preventing
    accidental writes and isolating caller-owned buffers. NumPy owners can
    explicitly re-enable write access with ``setflags(write=True)``; this is
    not an absolute immutability guarantee.
    """

    timestamp: EuRoCTimestampMetadata
    source_index: int
    source_stream: str
    reference_frame: str
    source_frame: str
    position_source_in_reference_m: Optional[np.ndarray]
    raw_quaternion_source_to_reference_asl_wxyz: Optional[np.ndarray]
    quaternion_source_to_reference_saru_wxyz: Optional[np.ndarray]
    status: str
    reason: Optional[str] = None
    physical_source_frame_identity: Literal["UNRESOLVED"] = "UNRESOLVED"
    body_frame_relationship: Literal["UNRESOLVED"] = "UNRESOLVED"

    def __post_init__(self) -> None:
        if isinstance(self.source_index, bool) or not isinstance(self.source_index, int) or self.source_index < 0:
            raise ValueError("source_index must be a non-negative integer.")
        if self.source_index != self.timestamp.source_row:
            raise ValueError("source_index must match timestamp.source_row for the same CSV record.")
        if not self.source_stream:
            raise ValueError("source_stream must not be empty.")
        if self.reference_frame != "R" or self.source_frame != "S":
            raise ValueError("EuRoC source poses must preserve the symbolic R and S frames.")
        if self.physical_source_frame_identity != "UNRESOLVED":
            raise ValueError("EuRoC source frame physical identity must remain UNRESOLVED.")
        if self.body_frame_relationship != "UNRESOLVED":
            raise ValueError("EuRoC source-to-body relationship must remain UNRESOLVED.")
        if self.status not in {"VALID", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported source pose status '{self.status}'.")

        position = _readonly_optional_copy(
            self.position_source_in_reference_m,
            shape=(3,),
            name="position_source_in_reference_m",
        )
        raw_quaternion = _readonly_optional_copy(
            self.raw_quaternion_source_to_reference_asl_wxyz,
            shape=(4,),
            name="raw_quaternion_source_to_reference_asl_wxyz",
        )
        converted_quaternion = _readonly_optional_copy(
            self.quaternion_source_to_reference_saru_wxyz,
            shape=(4,),
            name="quaternion_source_to_reference_saru_wxyz",
        )

        if converted_quaternion is not None:
            if raw_quaternion is None:
                raise ValueError("Converted source quaternion requires the raw ASL quaternion.")
            normalized_raw = normalize_quaternion(raw_quaternion, ordering="wxyz")
            expected = np.array(normalized_raw, dtype=np.float64, copy=True)
            expected[1:] *= -1.0
            if not np.allclose(converted_quaternion, expected, atol=1e-12, rtol=0.0):
                raise ValueError("Converted source quaternion is inconsistent with the raw ASL quaternion.")
        if self.status == "VALID":
            if self.timestamp.parse_status != "VALID" or self.timestamp.parsed_ns is None:
                raise ValueError("VALID source poses require a valid timestamp.")
            if position is None or raw_quaternion is None or converted_quaternion is None:
                raise ValueError("VALID source poses require position and both quaternion representations.")
            if float(np.linalg.norm(raw_quaternion)) <= 1e-12:
                raise ValueError("VALID source poses require a non-zero raw quaternion.")

        object.__setattr__(self, "position_source_in_reference_m", position)
        object.__setattr__(self, "raw_quaternion_source_to_reference_asl_wxyz", raw_quaternion)
        object.__setattr__(self, "quaternion_source_to_reference_saru_wxyz", converted_quaternion)


@dataclass(frozen=True)
class EuRoCGroundTruthPose:
    """Validated body-frame ground truth; raw EuRoC source poses are not this type.

    Construct only after a source-to-body transform has been scientifically
    established. EuRoC ``p_RS_R`` and ``q_RS`` rows must remain EuRoCSourcePose
    records until their S-to-B relationship is verified.
    """

    timestamp: EuRoCTimestampMetadata
    source_index: int
    position_R_in_B_m: Optional[np.ndarray]
    quaternion_RB_wxyz: Optional[np.ndarray]
    source: str
    status: str
    reason: Optional[str] = None
    pose_RB: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if isinstance(self.source_index, bool) or not isinstance(self.source_index, int) or self.source_index < 0:
            raise ValueError("source_index must be a non-negative integer.")
        if self.status == "VALID":
            if self.position_R_in_B_m is None or self.quaternion_RB_wxyz is None:
                raise ValueError("VALID ground-truth poses require position and quaternion arrays.")
            position = _readonly_copy(self.position_R_in_B_m, shape=(3,), name="position_R_in_B_m")
            quaternion = normalize_quaternion(self.quaternion_RB_wxyz, ordering="wxyz")
            quaternion = np.array(quaternion, dtype=np.float64, copy=True)
            quaternion.setflags(write=False)
            pose = SE3.from_rotation_translation(quaternion_to_rotation_matrix(quaternion, ordering="wxyz"), position)
            pose_matrix = np.array(validate_homogeneous_transform(pose.matrix, name="pose_RB"), dtype=np.float64, copy=True)
            if self.pose_RB is not None:
                supplied_pose = validate_homogeneous_transform(self.pose_RB, name="pose_RB")
                if not np.allclose(supplied_pose, pose_matrix, atol=1e-7, rtol=0.0):
                    raise ValueError("pose_RB is inconsistent with position_R_in_B_m and quaternion_RB_wxyz.")
            pose_matrix.setflags(write=False)
        else:
            position = None
            quaternion = None
            pose_matrix = None
        object.__setattr__(self, "position_R_in_B_m", position)
        object.__setattr__(self, "quaternion_RB_wxyz", quaternion)
        object.__setattr__(self, "pose_RB", pose_matrix)
        if self.status not in {"VALID", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported ground-truth status '{self.status}'.")


@dataclass(frozen=True)
class EuRoCDerivedCameraPose:
    timestamp_ns: int
    camera_name: str
    pose_RC: Optional[np.ndarray]
    raw_body_pose: EuRoCGroundTruthPose
    extrinsic: EuRoCSensorExtrinsic
    derivation: str
    status: str

    def __post_init__(self) -> None:
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, int) or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer.")
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        if self.status == "VALID":
            if self.raw_body_pose.status != "VALID":
                raise ValueError("VALID derived camera poses require a VALID raw_body_pose.")
            if self.raw_body_pose.pose_RB is None:
                raise ValueError("VALID derived camera poses require raw_body_pose.pose_RB.")
            if self.extrinsic.status != "AVAILABLE" or self.extrinsic.transform_destination_from_source is None:
                raise ValueError("VALID derived camera poses require an AVAILABLE sensor extrinsic.")
            body_pose = SE3(self.raw_body_pose.pose_RB)
            extrinsic_pose = SE3(self.extrinsic.transform_destination_from_source)
            derived_pose = body_pose.compose(extrinsic_pose)
            derived_matrix = np.array(validate_homogeneous_transform(derived_pose.matrix, name="pose_RC"), dtype=np.float64, copy=True)
            if self.pose_RC is not None:
                supplied_pose = validate_homogeneous_transform(self.pose_RC, name="pose_RC")
                if not np.allclose(supplied_pose, derived_matrix, atol=1e-7, rtol=0.0):
                    raise ValueError("pose_RC is inconsistent with pose_RB and the sensor extrinsic.")
            pose = derived_matrix
            pose.setflags(write=False)
        else:
            pose = None
        object.__setattr__(self, "pose_RC", pose)
        if self.status not in {"VALID", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported derived pose status '{self.status}'.")


@dataclass(frozen=True)
class EuRoCTUMPose:
    timestamp: EuRoCTimestampMetadata
    source_index: int
    position: Optional[np.ndarray]
    quaternion_xyzw: Optional[np.ndarray]
    pose_RC0: Optional[np.ndarray]
    provenance_status: str
    status: str = "UNAVAILABLE"
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.source_index, bool) or not isinstance(self.source_index, int) or self.source_index < 0:
            raise ValueError("source_index must be a non-negative integer.")
        if (self.position is None) != (self.quaternion_xyzw is None):
            raise ValueError("TUM position and quaternion must either both be available or both be unavailable.")
        if self.position is None:
            position = None
            quaternion = None
        else:
            position = _readonly_copy(self.position, shape=(3,), name="position")
            quaternion = normalize_quaternion(self.quaternion_xyzw, ordering="xyzw")
            quaternion = np.array(quaternion, dtype=np.float64, copy=True)
            quaternion.setflags(write=False)
        pose = None if self.pose_RC0 is None else validate_homogeneous_transform(self.pose_RC0, name="pose_RC0")
        if pose is not None:
            if position is None or quaternion is None:
                raise ValueError("pose_RC0 requires both TUM position and quaternion.")
            derived = SE3.from_rotation_translation(
                quaternion_to_rotation_matrix(quaternion, ordering="xyzw"),
                position,
            )
            if not np.allclose(pose, derived.matrix, atol=1e-7, rtol=0.0):
                raise ValueError("pose_RC0 is inconsistent with TUM position and quaternion_xyzw.")
            pose = np.array(pose, dtype=np.float64, copy=True)
            pose.setflags(write=False)
        if self.status not in {"VALID", "INVALID", "UNAVAILABLE"}:
            raise ValueError(f"Unsupported TUM pose status '{self.status}'.")
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "quaternion_xyzw", quaternion)
        object.__setattr__(self, "pose_RC0", pose)


@dataclass(frozen=True)
class EuRoCCameraFrame:
    camera_name: str
    source_index: int
    timestamp: EuRoCTimestampMetadata
    archive_path: Path
    archive_member: str
    image_path: Optional[Path]
    original_width: int
    original_height: int
    calibration: EuRoCCameraCalibration

    def __post_init__(self) -> None:
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        if isinstance(self.source_index, bool) or not isinstance(self.source_index, int) or self.source_index < 0:
            raise ValueError("source_index must be a non-negative integer.")
        if not isinstance(self.archive_path, Path):
            raise ValueError("archive_path must be a pathlib.Path.")
        if not self.archive_member:
            raise ValueError("archive_member must not be empty.")
        if self.image_path is not None and not isinstance(self.image_path, Path):
            raise ValueError("image_path must be a pathlib.Path or None.")
        if isinstance(self.original_width, bool) or not isinstance(self.original_width, int) or self.original_width <= 0:
            raise ValueError("original_width must be a positive integer.")
        if isinstance(self.original_height, bool) or not isinstance(self.original_height, int) or self.original_height <= 0:
            raise ValueError("original_height must be a positive integer.")


@dataclass(frozen=True)
class EuRoCImageRecord:
    camera_name: str
    source_row: int
    raw_timestamp: str
    parsed_timestamp_ns: Optional[int]
    expected_archive_member: str

    def __post_init__(self) -> None:
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        if isinstance(self.source_row, bool) or not isinstance(self.source_row, int) or self.source_row < 0:
            raise ValueError("source_row must be a non-negative integer.")
        if not isinstance(self.raw_timestamp, str):
            raise ValueError("raw_timestamp must be a string.")
        if self.parsed_timestamp_ns is not None and (
            isinstance(self.parsed_timestamp_ns, bool)
            or not isinstance(self.parsed_timestamp_ns, int)
            or self.parsed_timestamp_ns < 0
        ):
            raise ValueError("parsed_timestamp_ns must be a non-negative integer or None.")
        if not self.expected_archive_member:
            raise ValueError("expected_archive_member must not be empty.")


@dataclass(frozen=True)
class EuRoCDuplicateImageRecord:
    camera_name: str
    archive_member: str
    records: tuple[EuRoCImageRecord, ...]

    def __post_init__(self) -> None:
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        if not self.archive_member:
            raise ValueError("archive_member must not be empty.")
        if not isinstance(self.records, tuple) or len(self.records) < 2:
            raise ValueError("Duplicate image records require at least two records.")
        if any(
            record.camera_name != self.camera_name
            or record.expected_archive_member != self.archive_member
            for record in self.records
        ):
            raise ValueError("Duplicate image records must match their camera and archive member.")
        source_rows = tuple(record.source_row for record in self.records)
        if source_rows != tuple(sorted(set(source_rows))):
            raise ValueError("Duplicate image records must have unique, ordered source rows.")


@dataclass(frozen=True)
class EuRoCOrphanImageRecord:
    camera_name: str
    archive_member: str

    def __post_init__(self) -> None:
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        if not self.archive_member:
            raise ValueError("archive_member must not be empty.")


@dataclass(frozen=True)
class EuRoCMissingCameraCSV:
    camera_name: str
    expected_archive_member: str

    def __post_init__(self) -> None:
        if self.camera_name not in {"cam0", "cam1"}:
            raise ValueError("camera_name must be 'cam0' or 'cam1'.")
        if not self.expected_archive_member:
            raise ValueError("expected_archive_member must not be empty.")


@dataclass(frozen=True)
class EuRoCStereoSync:
    """One exact timestamp pair; optional frame references preserve identity."""

    cam0_source_index: int
    cam1_source_index: Optional[int]
    cam0_timestamp_ns: int
    cam1_timestamp_ns: Optional[int]
    residual_ns: Optional[int]
    status: str
    cam0_frame: Optional[EuRoCCameraFrame] = None
    cam1_frame: Optional[EuRoCCameraFrame] = None

    def __post_init__(self) -> None:
        for name, value in (("cam0_source_index", self.cam0_source_index), ("cam0_timestamp_ns", self.cam0_timestamp_ns)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.cam1_source_index is not None:
            if isinstance(self.cam1_source_index, bool) or not isinstance(self.cam1_source_index, int) or self.cam1_source_index < 0:
                raise ValueError("cam1_source_index must be a non-negative integer or None.")
        if self.cam1_timestamp_ns is not None:
            if isinstance(self.cam1_timestamp_ns, bool) or not isinstance(self.cam1_timestamp_ns, int) or self.cam1_timestamp_ns < 0:
                raise ValueError("cam1_timestamp_ns must be a non-negative integer or None.")
        if self.cam1_timestamp_ns is not None:
            if self.status == "EXACT_MATCH" and self.cam0_timestamp_ns != self.cam1_timestamp_ns:
                raise ValueError("EXACT_MATCH requires equal cam0 and cam1 timestamps.")
            if self.status == "EXACT_MATCH" and self.residual_ns != 0:
                raise ValueError("EXACT_MATCH requires residual_ns equal to zero.")
        if self.status == "EXACT_MATCH":
            if self.cam1_source_index is None or self.cam1_timestamp_ns is None:
                raise ValueError("EXACT_MATCH requires cam1_source_index and cam1_timestamp_ns.")
            if self.residual_ns is None:
                raise ValueError("EXACT_MATCH requires residual_ns equal to zero.")
            if self.cam0_timestamp_ns != self.cam1_timestamp_ns or self.residual_ns != 0:
                raise ValueError("EXACT_MATCH requires equal timestamps and zero residual.")
            if self.cam0_frame is not None and (
                self.cam0_frame.camera_name != "cam0"
                or self.cam0_frame.source_index != self.cam0_source_index
                or self.cam0_frame.timestamp.parsed_ns != self.cam0_timestamp_ns
                or self.cam0_frame.timestamp.parse_status != "VALID"
            ):
                raise ValueError("cam0_frame does not match the synchronization identity.")
            if self.cam1_frame is not None and (
                self.cam1_frame.camera_name != "cam1"
                or self.cam1_frame.source_index != self.cam1_source_index
                or self.cam1_frame.timestamp.parsed_ns != self.cam1_timestamp_ns
                or self.cam1_frame.timestamp.parse_status != "VALID"
            ):
                raise ValueError("cam1_frame does not match the synchronization identity.")
        elif self.cam0_frame is not None or self.cam1_frame is not None:
            raise ValueError("Camera frame references are only valid for EXACT_MATCH records.")
        if self.status in {"UNMATCHED_CAM0", "UNMATCHED_CAM1", "INVALID_TIMESTAMP", "DUPLICATE_TIMESTAMP"}:
            if self.residual_ns is not None:
                raise ValueError("Unmatched or invalid stereo records must not have a residual_ns.")
        if self.status not in {"EXACT_MATCH", "UNMATCHED_CAM0", "UNMATCHED_CAM1", "INVALID_TIMESTAMP", "DUPLICATE_TIMESTAMP"}:
            raise ValueError(f"Unsupported stereo sync status '{self.status}'.")


@dataclass(frozen=True)
class EuRoCStereoFrameIssue:
    frame: EuRoCCameraFrame
    reason: str

    def __post_init__(self) -> None:
        if self.reason not in {
            "NO_EXACT_TIMESTAMP_MATCH",
            "INVALID_TIMESTAMP",
            "AMBIGUOUS_DUPLICATE_TIMESTAMP",
        }:
            raise ValueError(f"Unsupported stereo frame issue '{self.reason}'.")


@dataclass(frozen=True)
class EuRoCAmbiguousStereoGroup:
    timestamp_ns: int
    cam0_frames: tuple[EuRoCCameraFrame, ...]
    cam1_frames: tuple[EuRoCCameraFrame, ...]

    def __post_init__(self) -> None:
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, int) or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer.")
        if len(self.cam0_frames) < 2 and len(self.cam1_frames) < 2:
            raise ValueError("Ambiguous stereo groups require duplicate records in at least one camera.")
        for camera_name, frames in (("cam0", self.cam0_frames), ("cam1", self.cam1_frames)):
            if not isinstance(frames, tuple):
                raise ValueError(f"{camera_name}_frames must be a tuple.")
            if tuple(frame.source_index for frame in frames) != tuple(sorted(frame.source_index for frame in frames)):
                raise ValueError(f"{camera_name}_frames must preserve source-row ordering.")
            if len({frame.source_index for frame in frames}) != len(frames):
                raise ValueError(f"{camera_name}_frames must have unique source rows.")
            if any(
                frame.camera_name != camera_name
                or frame.timestamp.parse_status != "VALID"
                or frame.timestamp.parsed_ns != self.timestamp_ns
                for frame in frames
            ):
                raise ValueError(f"{camera_name}_frames must have the group's valid timestamp.")


@dataclass(frozen=True)
class EuRoCStereoSyncResult:
    """Deterministic partition of camera frames by exact-sync outcome.

    Duplicate timestamp groups are withheld from matching. Invalid timestamps
    and valid unmatched frames remain separately identifiable.
    """

    matched_pairs: tuple[EuRoCStereoSync, ...] = ()
    unmatched_cam0: tuple[EuRoCStereoFrameIssue, ...] = ()
    unmatched_cam1: tuple[EuRoCStereoFrameIssue, ...] = ()
    ambiguous_timestamp_groups: tuple[EuRoCAmbiguousStereoGroup, ...] = ()
    invalid_timestamp_cam0: tuple[EuRoCStereoFrameIssue, ...] = ()
    invalid_timestamp_cam1: tuple[EuRoCStereoFrameIssue, ...] = ()

    def __post_init__(self) -> None:
        tuple_fields = (
            ("matched_pairs", self.matched_pairs, EuRoCStereoSync),
            ("unmatched_cam0", self.unmatched_cam0, EuRoCStereoFrameIssue),
            ("unmatched_cam1", self.unmatched_cam1, EuRoCStereoFrameIssue),
            ("ambiguous_timestamp_groups", self.ambiguous_timestamp_groups, EuRoCAmbiguousStereoGroup),
            ("invalid_timestamp_cam0", self.invalid_timestamp_cam0, EuRoCStereoFrameIssue),
            ("invalid_timestamp_cam1", self.invalid_timestamp_cam1, EuRoCStereoFrameIssue),
        )
        for name, records, record_type in tuple_fields:
            if not isinstance(records, tuple) or not all(isinstance(record, record_type) for record in records):
                raise ValueError(f"{name} must be a tuple of {record_type.__name__} records.")
        if any(pair.status != "EXACT_MATCH" or pair.cam0_frame is None or pair.cam1_frame is None for pair in self.matched_pairs):
            raise ValueError("matched_pairs must contain exact matches with both camera frame references.")
        if any(issue.frame.camera_name != "cam0" or issue.reason != "NO_EXACT_TIMESTAMP_MATCH" for issue in self.unmatched_cam0):
            raise ValueError("unmatched_cam0 must contain cam0 records without an exact timestamp match.")
        if any(issue.frame.camera_name != "cam1" or issue.reason != "NO_EXACT_TIMESTAMP_MATCH" for issue in self.unmatched_cam1):
            raise ValueError("unmatched_cam1 must contain cam1 records without an exact timestamp match.")
        if any(issue.frame.timestamp.parse_status != "VALID" or issue.frame.timestamp.parsed_ns is None for issue in (*self.unmatched_cam0, *self.unmatched_cam1)):
            raise ValueError("Unmatched frames must have valid timestamps.")
        if any(issue.frame.camera_name != "cam0" or issue.reason != "INVALID_TIMESTAMP" for issue in self.invalid_timestamp_cam0):
            raise ValueError("invalid_timestamp_cam0 must contain invalid cam0 timestamp records.")
        if any(issue.frame.camera_name != "cam1" or issue.reason != "INVALID_TIMESTAMP" for issue in self.invalid_timestamp_cam1):
            raise ValueError("invalid_timestamp_cam1 must contain invalid cam1 timestamp records.")
        if any(issue.frame.timestamp.parse_status == "VALID" and issue.frame.timestamp.parsed_ns is not None for issue in (*self.invalid_timestamp_cam0, *self.invalid_timestamp_cam1)):
            raise ValueError("Invalid timestamp records must have invalid or missing timestamps.")

        frame_references = [
            frame
            for pair in self.matched_pairs
            for frame in (pair.cam0_frame, pair.cam1_frame)
        ]
        frame_references.extend(issue.frame for issue in (*self.unmatched_cam0, *self.unmatched_cam1, *self.invalid_timestamp_cam0, *self.invalid_timestamp_cam1))
        for group in self.ambiguous_timestamp_groups:
            frame_references.extend((*group.cam0_frames, *group.cam1_frames))
        identities = [
            (frame.archive_path, frame.camera_name, frame.source_index)
            for frame in frame_references
        ]
        if len(identities) != len(set(identities)):
            raise ValueError("A camera frame may appear in only one synchronization outcome.")

    @property
    def unmatched_records(self) -> tuple[EuRoCStereoFrameIssue, ...]:
        issues = [*self.unmatched_cam0, *self.unmatched_cam1, *self.invalid_timestamp_cam0, *self.invalid_timestamp_cam1]
        for group in self.ambiguous_timestamp_groups:
            issues.extend(
                EuRoCStereoFrameIssue(frame, "AMBIGUOUS_DUPLICATE_TIMESTAMP")
                for frame in (*group.cam0_frames, *group.cam1_frames)
            )
        return tuple(sorted(issues, key=lambda issue: (issue.frame.camera_name, issue.frame.source_index)))


@dataclass(frozen=True)
class EuRoCIntegrityDiagnostics:
    """Aggregate source-qualified issues, with missing images kept separate.

    ``invalid_rows`` contains one reference per affected stream row and is the
    union of ``invalid_timestamp_rows`` and ``malformed_values``. Missing image
    references are not invalid rows; their tuple preserves each camera CSV row.
    ``unmatched_stereo`` contains every frame not in a unique exact pair,
    including valid unmatched, invalid-timestamp, and ambiguous duplicate frames.
    """

    duplicate_timestamps: tuple[int, ...]
    non_monotonic_rows: tuple[int, ...]
    invalid_rows: tuple[EuRoCSourceRow, ...]
    missing_images: tuple[EuRoCImageRecord, ...]
    unmatched_stereo: tuple[EuRoCStereoFrameIssue, ...]
    malformed_values: tuple[EuRoCSourceRow, ...]
    invalid_timestamp_rows: tuple[EuRoCSourceRow, ...] = ()
    missing_camera_csvs: tuple[EuRoCMissingCameraCSV, ...] = ()
    duplicate_image_records: tuple[EuRoCDuplicateImageRecord, ...] = ()
    orphan_image_records: tuple[EuRoCOrphanImageRecord, ...] = ()

    def __post_init__(self) -> None:
        integer_fields = (
            ("duplicate_timestamps", self.duplicate_timestamps),
            ("non_monotonic_rows", self.non_monotonic_rows),
        )
        for name, value in integer_fields:
            if not isinstance(value, tuple):
                raise ValueError(f"{name} must be a tuple.")
            if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in value):
                raise ValueError(f"{name} must contain non-negative integers.")

        record_fields = (
            ("invalid_rows", self.invalid_rows, EuRoCSourceRow),
            ("missing_images", self.missing_images, EuRoCImageRecord),
            ("malformed_values", self.malformed_values, EuRoCSourceRow),
            ("invalid_timestamp_rows", self.invalid_timestamp_rows, EuRoCSourceRow),
            ("missing_camera_csvs", self.missing_camera_csvs, EuRoCMissingCameraCSV),
            ("duplicate_image_records", self.duplicate_image_records, EuRoCDuplicateImageRecord),
            ("orphan_image_records", self.orphan_image_records, EuRoCOrphanImageRecord),
            ("unmatched_stereo", self.unmatched_stereo, EuRoCStereoFrameIssue),
        )
        for name, value, record_type in record_fields:
            if not isinstance(value, tuple):
                raise ValueError(f"{name} must be a tuple.")
            if not all(isinstance(item, record_type) for item in value):
                raise ValueError(f"{name} must contain {record_type.__name__} records.")
