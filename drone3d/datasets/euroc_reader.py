from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from ..geometry.transforms import validate_homogeneous_transform
from .euroc_types import (
    asl_quaternion_to_saru_wxyz,
    EuRoCCameraCalibration,
    EuRoCCameraFrame,
    EuRoCIMUCalibration,
    EuRoCIMUSample,
    EuRoCAmbiguousStereoGroup,
    EuRoCDuplicateImageRecord,
    EuRoCImageRecord,
    EuRoCIntegrityDiagnostics,
    EuRoCMissingCameraCSV,
    EuRoCOrphanImageRecord,
    EuRoCSensorExtrinsic,
    EuRoCSequenceMetadata,
    EuRoCSourceRow,
    EuRoCSourcePose,
    EuRoCStereoFrameIssue,
    EuRoCStereoSync,
    EuRoCStereoSyncResult,
    EuRoCTimestampMetadata,
)


@dataclass(frozen=True)
class EuRoCStreamDiagnostics:
    """Per-stream data-row counts and source-qualified integrity details.

    ``invalid_rows`` counts unique rows with an invalid timestamp or malformed
    record. Missing image files are counted separately and are not invalid rows.
    ``missing_image_members`` counts missing CSV references, including repeated
    references; ``orphan_image_members`` counts unique unreferenced ZIP members.
    """

    csv_rows: int
    valid_rows: int
    invalid_rows: int
    csv_present: bool = True
    missing_image_members: int = 0
    orphan_image_members: int = 0
    duplicate_timestamps: tuple[int, ...] = ()
    non_monotonic_source_indices: tuple[int, ...] = ()
    malformed_rows: tuple[int, ...] = ()
    invalid_timestamp_rows: tuple[int, ...] = ()
    filename_mismatch_rows: tuple[int, ...] = ()
    first_valid_timestamp_ns: Optional[int] = None
    last_valid_timestamp_ns: Optional[int] = None
    missing_image_records: tuple[EuRoCImageRecord, ...] = ()
    duplicate_image_records: tuple[EuRoCDuplicateImageRecord, ...] = ()
    orphan_image_records: tuple[EuRoCOrphanImageRecord, ...] = ()


@dataclass(frozen=True)
class EuRoCReaderResult:
    """Reader output; ``ground_truth`` contains source-frame ``EuRoCSourcePose`` records.

    These records preserve ``state_groundtruth_estimate0`` values in symbolic
    frames R and S. S's physical identity and its relationship to B are unresolved;
    the records are not body poses and imply no body or camera pose.
    """

    sequence: EuRoCSequenceMetadata
    camera_frames: dict[str, tuple[EuRoCCameraFrame, ...]]
    imu_samples: tuple[EuRoCIMUSample, ...]
    ground_truth: tuple[EuRoCSourcePose, ...]
    calibrations: dict[str, EuRoCCameraCalibration]
    imu_calibration: Optional[EuRoCIMUCalibration]
    camera_diagnostics: dict[str, EuRoCStreamDiagnostics]
    imu_diagnostics: EuRoCStreamDiagnostics
    ground_truth_diagnostics: EuRoCStreamDiagnostics
    integrity: EuRoCIntegrityDiagnostics
    stereo_sync: EuRoCStereoSyncResult = EuRoCStereoSyncResult()


class EuRoCZipReader:
    """Read EuRoC ZIP metadata and individual image members without extraction."""

    def __init__(self, archive_path: Path | str) -> None:
        self.archive_path = Path(archive_path)
        if not self.archive_path.is_file():
            raise FileNotFoundError(f"EuRoC ZIP archive not found: {self.archive_path}")
        if self.archive_path.suffix.lower() != ".zip":
            raise ValueError("EuRoC reader requires a .zip archive.")

    def load_sequence(self, name: Optional[str] = None, group: Optional[str] = None) -> EuRoCReaderResult:
        sequence_name = name or self.archive_path.stem
        sequence_group = group or (
            self.archive_path.parent.parent.name
            if self.archive_path.parent.name
            else "unknown"
        )
        sequence = EuRoCSequenceMetadata(
            name=sequence_name,
            group=sequence_group,
            archive_path=self.archive_path,
            archive_format="zip",
        )

        calibrations = self._load_calibrations()
        camera_frames: dict[str, tuple[EuRoCCameraFrame, ...]] = {}
        camera_diagnostics: dict[str, EuRoCStreamDiagnostics] = {}

        for camera_name in ("cam0", "cam1"):
            frames, diagnostics = self._load_camera_stream(camera_name, calibrations[camera_name])
            camera_frames[camera_name] = frames
            camera_diagnostics[camera_name] = diagnostics

        imu_samples, imu_diagnostics = self._load_imu_stream()
        ground_truth, gt_diagnostics = self._load_ground_truth()
        imu_calibration = self._load_imu_calibration(calibrations)

        duplicate_timestamps = tuple(sorted(set(
            timestamp
            for diagnostics in camera_diagnostics.values()
            for timestamp in diagnostics.duplicate_timestamps
        ) | set(imu_diagnostics.duplicate_timestamps) | set(gt_diagnostics.duplicate_timestamps)))

        non_monotonic_rows = tuple(sorted(set(
            index
            for diagnostics in camera_diagnostics.values()
            for index in diagnostics.non_monotonic_source_indices
        ) | set(imu_diagnostics.non_monotonic_source_indices) | set(gt_diagnostics.non_monotonic_source_indices)))

        stream_diagnostics = tuple(camera_diagnostics.items()) + (
            ("imu0", imu_diagnostics),
            ("state_groundtruth_estimate0", gt_diagnostics),
        )
        invalid_timestamp_rows = tuple(sorted({
            EuRoCSourceRow(stream_name, row)
            for stream_name, diagnostics in stream_diagnostics
            for row in diagnostics.invalid_timestamp_rows
        }, key=lambda row: (row.stream_name, row.source_row)))
        malformed_values = tuple(sorted({
            EuRoCSourceRow(stream_name, row)
            for stream_name, diagnostics in stream_diagnostics
            for row in diagnostics.malformed_rows
        }, key=lambda row: (row.stream_name, row.source_row)))
        invalid_rows = tuple(sorted(
            set(invalid_timestamp_rows) | set(malformed_values),
            key=lambda row: (row.stream_name, row.source_row),
        ))

        missing_images = tuple(sorted(
            (
                record
                for diagnostics in camera_diagnostics.values()
                for record in diagnostics.missing_image_records
            ),
            key=lambda record: (record.camera_name, record.source_row),
        ))
        duplicate_image_records = tuple(sorted(
            (
                record
                for diagnostics in camera_diagnostics.values()
                for record in diagnostics.duplicate_image_records
            ),
            key=lambda record: (record.camera_name, record.archive_member),
        ))
        orphan_image_records = tuple(sorted(
            (
                record
                for diagnostics in camera_diagnostics.values()
                for record in diagnostics.orphan_image_records
            ),
            key=lambda record: (record.camera_name, record.archive_member),
        ))
        missing_camera_csvs = tuple(
            EuRoCMissingCameraCSV(camera_name, f"mav0/{camera_name}/data.csv")
            for camera_name, diagnostics in camera_diagnostics.items()
            if not diagnostics.csv_present
        )

        stereo_sync = self._synchronize_stereo(camera_frames["cam0"], camera_frames["cam1"])

        integrity = EuRoCIntegrityDiagnostics(
            duplicate_timestamps=duplicate_timestamps,
            non_monotonic_rows=non_monotonic_rows,
            invalid_rows=invalid_rows,
            missing_images=missing_images,
            unmatched_stereo=stereo_sync.unmatched_records,
            malformed_values=malformed_values,
            invalid_timestamp_rows=invalid_timestamp_rows,
            missing_camera_csvs=missing_camera_csvs,
            duplicate_image_records=duplicate_image_records,
            orphan_image_records=orphan_image_records,
        )

        return EuRoCReaderResult(
            sequence=sequence,
            camera_frames=camera_frames,
            imu_samples=imu_samples,
            ground_truth=ground_truth,
            calibrations=calibrations,
            imu_calibration=imu_calibration,
            camera_diagnostics=camera_diagnostics,
            imu_diagnostics=imu_diagnostics,
            ground_truth_diagnostics=gt_diagnostics,
            stereo_sync=stereo_sync,
            integrity=integrity,
        )

    @staticmethod
    def _synchronize_stereo(
        cam0_frames: tuple[EuRoCCameraFrame, ...],
        cam1_frames: tuple[EuRoCCameraFrame, ...],
    ) -> EuRoCStereoSyncResult:
        timestamp_groups: dict[str, dict[int, list[EuRoCCameraFrame]]] = {
            "cam0": {},
            "cam1": {},
        }
        invalid_timestamp_cam0: list[EuRoCStereoFrameIssue] = []
        invalid_timestamp_cam1: list[EuRoCStereoFrameIssue] = []

        for camera_name, frames, invalid_records in (
            ("cam0", cam0_frames, invalid_timestamp_cam0),
            ("cam1", cam1_frames, invalid_timestamp_cam1),
        ):
            for frame in frames:
                timestamp = frame.timestamp
                if timestamp.parse_status != "VALID" or timestamp.parsed_ns is None:
                    invalid_records.append(EuRoCStereoFrameIssue(frame, "INVALID_TIMESTAMP"))
                    continue
                timestamp_groups[camera_name].setdefault(timestamp.parsed_ns, []).append(frame)

        matched_pairs: list[EuRoCStereoSync] = []
        unmatched_cam0: list[EuRoCStereoFrameIssue] = []
        unmatched_cam1: list[EuRoCStereoFrameIssue] = []
        ambiguous_groups: list[EuRoCAmbiguousStereoGroup] = []

        timestamps = sorted(set(timestamp_groups["cam0"]) | set(timestamp_groups["cam1"]))
        for timestamp_ns in timestamps:
            cam0_group = tuple(timestamp_groups["cam0"].get(timestamp_ns, ()))
            cam1_group = tuple(timestamp_groups["cam1"].get(timestamp_ns, ()))

            if len(cam0_group) > 1 or len(cam1_group) > 1:
                ambiguous_groups.append(
                    EuRoCAmbiguousStereoGroup(timestamp_ns, cam0_group, cam1_group)
                )
            elif len(cam0_group) == 1 and len(cam1_group) == 1:
                cam0_frame = cam0_group[0]
                cam1_frame = cam1_group[0]
                matched_pairs.append(EuRoCStereoSync(
                    cam0_source_index=cam0_frame.source_index,
                    cam1_source_index=cam1_frame.source_index,
                    cam0_timestamp_ns=timestamp_ns,
                    cam1_timestamp_ns=timestamp_ns,
                    residual_ns=0,
                    status="EXACT_MATCH",
                    cam0_frame=cam0_frame,
                    cam1_frame=cam1_frame,
                ))
            elif cam0_group:
                unmatched_cam0.append(
                    EuRoCStereoFrameIssue(cam0_group[0], "NO_EXACT_TIMESTAMP_MATCH")
                )
            elif cam1_group:
                unmatched_cam1.append(
                    EuRoCStereoFrameIssue(cam1_group[0], "NO_EXACT_TIMESTAMP_MATCH")
                )

        return EuRoCStereoSyncResult(
            matched_pairs=tuple(matched_pairs),
            unmatched_cam0=tuple(unmatched_cam0),
            unmatched_cam1=tuple(unmatched_cam1),
            ambiguous_timestamp_groups=tuple(ambiguous_groups),
            invalid_timestamp_cam0=tuple(invalid_timestamp_cam0),
            invalid_timestamp_cam1=tuple(invalid_timestamp_cam1),
        )

    def load_image_bytes(self, member: str) -> bytes:
        if not member:
            raise ValueError("archive member must not be empty.")
        with zipfile.ZipFile(self.archive_path, "r") as archive:
            try:
                with archive.open(member, "r") as source:
                    return source.read()
            except KeyError as exc:
                raise FileNotFoundError(f"ZIP image member not found: {member}") from exc

    def load_image_frame(self, frame: EuRoCCameraFrame) -> bytes:
        return self.load_image_bytes(frame.archive_member)

    def _read_csv(self, member: str) -> list[list[str]]:
        with zipfile.ZipFile(self.archive_path, "r") as archive:
            try:
                with archive.open(member, "r") as source:
                    text = io.TextIOWrapper(source, encoding="utf-8", newline="")
                    return list(csv.reader(text))
            except KeyError:
                return []

    def _zip_names(self) -> set[str]:
        with zipfile.ZipFile(self.archive_path, "r") as archive:
            return set(archive.namelist())

    def _parse_timestamp(self, raw_token: str, source_row: int, integrity_flags: tuple[str, ...] = ()) -> EuRoCTimestampMetadata:
        raw_token = raw_token.strip()
        if not raw_token:
            return EuRoCTimestampMetadata(raw_token, None, source_row, "MISSING", integrity_flags, "Missing timestamp field")
        try:
            parsed = int(raw_token)
        except (TypeError, ValueError):
            return EuRoCTimestampMetadata(raw_token, None, source_row, "INVALID_SYNTAX", integrity_flags, "Timestamp is not an integer")
        if parsed < 0:
            return EuRoCTimestampMetadata(raw_token, None, source_row, "INVALID_NEGATIVE", integrity_flags, "Timestamp is negative")
        return EuRoCTimestampMetadata(raw_token, parsed, source_row, "VALID", integrity_flags)

    def _load_calibrations(self) -> dict[str, EuRoCCameraCalibration]:
        result: dict[str, EuRoCCameraCalibration] = {}
        for camera_name in ("cam0", "cam1"):
            values = self._read_sensor_yaml(f"mav0/{camera_name}/sensor.yaml")
            intrinsics = values.get("intrinsics")
            distortion = values.get("distortion_coefficients")
            resolution = values.get("resolution")
            matrix_values = values.get("T_BS")

            status = "AVAILABLE"
            reason = None
            intrinsics_array = None
            distortion_array = None
            extrinsic_array = None

            if not isinstance(intrinsics, list) or len(intrinsics) != 4:
                status = "INVALID" if status == "AVAILABLE" else status
                reason = "Camera intrinsics must contain fu, fv, cu, cv."
            else:
                fu, fv, cu, cv = (float(value) for value in intrinsics)
                intrinsics_array = np.array([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]], dtype=np.float64)

            if not isinstance(distortion, list) or len(distortion) != 4:
                status = "INVALID"
                reason = reason or "Radial-tangential distortion must contain four coefficients."
            else:
                try:
                    distortion_array = np.asarray(distortion, dtype=np.float64)
                except (TypeError, ValueError):
                    status = "INVALID"
                    reason = reason or "Distortion coefficients are not numeric."

            width = height = None
            if isinstance(resolution, list) and len(resolution) == 2:
                try:
                    width, height = int(resolution[0]), int(resolution[1])
                except (TypeError, ValueError):
                    status = "INVALID"
                    reason = reason or "Camera resolution is invalid."

            if isinstance(matrix_values, list) and len(matrix_values) == 16:
                try:
                    extrinsic_array = np.asarray(matrix_values, dtype=np.float64).reshape(4, 4)
                except (TypeError, ValueError):
                    status = "INVALID"
                    reason = reason or "T_BS matrix is not numeric."

            if status != "AVAILABLE" or intrinsics_array is None or distortion_array is None or width is None or height is None:
                raise ValueError(
                    f"EuRoC {camera_name} calibration is unavailable or invalid: {reason or 'missing required calibration fields'}"
                )
            else:
                result[camera_name] = EuRoCCameraCalibration(
                    camera_name=camera_name,
                    original_intrinsics=intrinsics_array,
                    effective_intrinsics=None,
                    distortion_coefficients=distortion_array,
                    distortion_model="radial-tangential",
                    original_width=width,
                    original_height=height,
                    effective_width=None,
                    effective_height=None,
                    extrinsic_body_from_camera=extrinsic_array,
                    source=f"mav0/{camera_name}/sensor.yaml",
                    status="AVAILABLE",
                    reason=None,
                )
        return result

    def _read_sensor_yaml(self, member: str) -> dict[str, object]:
        with zipfile.ZipFile(self.archive_path, "r") as archive:
            try:
                text = archive.read(member).decode("utf-8")
            except KeyError:
                return {}

        values: dict[str, object] = {}
        resolution_match = re.search(r"^resolution:\s*\[([^\]]+)\]", text, re.M)
        if resolution_match:
            values["resolution"] = [int(value.strip()) for value in resolution_match.group(1).split(",")]

        intrinsics_match = re.search(r"^intrinsics:\s*\[([^\]]+)\]", text, re.M)
        if intrinsics_match:
            values["intrinsics"] = [float(value.strip()) for value in intrinsics_match.group(1).split(",")]

        distortion_match = re.search(r"^distortion_coefficients:\s*\[([^\]]+)\]", text, re.M)
        if distortion_match:
            values["distortion_coefficients"] = [float(value.strip()) for value in distortion_match.group(1).replace("\n", " ").split(",")]

        tbs_match = re.search(r"T_BS:\s*\n\s*cols:\s*4\s*\n\s*rows:\s*4\s*\n\s*data:\s*\[([^\]]+)\]", text, re.S)
        if tbs_match:
            values["T_BS"] = [float(value.strip()) for value in tbs_match.group(1).replace("\n", " ").split(",")]

        rate_match = re.search(r"^rate_hz:\s*([0-9.eE+-]+)", text, re.M)
        if rate_match:
            values["rate_hz"] = float(rate_match.group(1))

        for key in (
            "gyroscope_noise_density",
            "gyroscope_random_walk",
            "accelerometer_noise_density",
            "accelerometer_random_walk",
        ):
            match = re.search(rf"^{key}:\s*([0-9.eE+-]+)", text, re.M)
            if match:
                values[key] = float(match.group(1))

        return values

    def _load_imu_calibration(self, calibrations: dict[str, EuRoCCameraCalibration]) -> Optional[EuRoCIMUCalibration]:
        values = self._read_sensor_yaml("mav0/imu0/sensor.yaml")
        if not values:
            return None
        matrix_values = values.get("T_BS")
        extrinsic_array = None
        if isinstance(matrix_values, list) and len(matrix_values) == 16:
            extrinsic_array = np.asarray(matrix_values, dtype=np.float64).reshape(4, 4)
        extrinsic_status = "AVAILABLE" if extrinsic_array is not None else "UNAVAILABLE"
        extrinsic = EuRoCSensorExtrinsic(
            source_frame="I",
            destination_frame="B",
            transform_destination_from_source=extrinsic_array,
            source="mav0/imu0/sensor.yaml",
            status=extrinsic_status,
            reason=None if extrinsic_array is not None else "IMU T_BS matrix is missing.",
        )

        gyro = {
            key: float(values[key])
            for key in ("gyroscope_noise_density", "gyroscope_random_walk")
            if key in values
        }
        accel = {
            key: float(values[key])
            for key in ("accelerometer_noise_density", "accelerometer_random_walk")
            if key in values
        }

        return EuRoCIMUCalibration(
            extrinsic_body_from_imu=extrinsic,
            nominal_frequency_hz=float(values.get("rate_hz", 200.0)),
            gyroscope_noise_parameters=gyro or None,
            accelerometer_noise_parameters=accel or None,
            source="mav0/imu0/sensor.yaml",
            status="AVAILABLE" if extrinsic_status == "AVAILABLE" else "UNAVAILABLE",
        )

    def _load_camera_stream(self, camera_name: str, calibration: EuRoCCameraCalibration) -> tuple[tuple[EuRoCCameraFrame, ...], EuRoCStreamDiagnostics]:
        names = self._zip_names()
        csv_member = f"mav0/{camera_name}/data.csv"
        csv_present = csv_member in names
        rows = self._read_csv(csv_member)
        png_prefix = f"mav0/{camera_name}/data/"
        png_members = {name for name in names if name.startswith(png_prefix) and name.endswith(".png")}

        frames: list[EuRoCCameraFrame] = []
        malformed: list[int] = []
        invalid_timestamp_rows: list[int] = []
        filename_mismatches: list[int] = []
        duplicate_timestamp_values: set[int] = set()
        non_monotonic_source_indices: set[int] = set()
        missing_image_records: list[EuRoCImageRecord] = []
        valid_timestamps: list[int] = []

        csv_filename_set: set[str] = set()
        records_by_member: dict[str, list[EuRoCImageRecord]] = {}

        for source_row, row in enumerate(rows[1:] if rows else [], start=1):
            if len(row) != 2:
                malformed.append(source_row)
                if row and self._parse_timestamp(row[0], source_row).parsed_ns is None:
                    invalid_timestamp_rows.append(source_row)
                continue

            raw_token = row[0]
            filename = row[1].strip()
            timestamp = self._parse_timestamp(raw_token, source_row)
            if timestamp.parsed_ns is None:
                invalid_timestamp_rows.append(source_row)
            if not filename:
                malformed.append(source_row)
                continue

            member = f"{png_prefix}{filename}"

            if timestamp.parsed_ns is not None:
                if timestamp.parsed_ns in valid_timestamps:
                    duplicate_timestamp_values.add(timestamp.parsed_ns)
                if valid_timestamps and timestamp.parsed_ns < valid_timestamps[-1]:
                    non_monotonic_source_indices.add(source_row)
                valid_timestamps.append(timestamp.parsed_ns)

            if filename != f"{timestamp.raw_token}.png":
                filename_mismatches.append(source_row)
            image_record = EuRoCImageRecord(
                camera_name=camera_name,
                source_row=source_row,
                raw_timestamp=raw_token,
                parsed_timestamp_ns=timestamp.parsed_ns,
                expected_archive_member=member,
            )
            records_by_member.setdefault(member, []).append(image_record)
            if member not in png_members:
                missing_image_records.append(image_record)

            csv_filename_set.add(member)
            frames.append(EuRoCCameraFrame(
                camera_name=camera_name,
                source_index=source_row,
                timestamp=timestamp,
                archive_path=self.archive_path,
                archive_member=member,
                image_path=None,
                original_width=calibration.original_width,
                original_height=calibration.original_height,
                calibration=calibration,
            ))

        orphan_members = png_members - csv_filename_set
        duplicate_image_records = tuple(
            EuRoCDuplicateImageRecord(camera_name, member, tuple(records))
            for member, records in sorted(records_by_member.items())
            if len(records) > 1
        )
        orphan_image_records = tuple(
            EuRoCOrphanImageRecord(camera_name, member)
            for member in sorted(orphan_members)
        )
        duplicate_rows = tuple(sorted(duplicate_timestamp_values))
        first_valid = valid_timestamps[0] if valid_timestamps else None
        last_valid = valid_timestamps[-1] if valid_timestamps else None

        diagnostics = EuRoCStreamDiagnostics(
            csv_rows=len(rows) - 1 if rows else 0,
            valid_rows=sum(1 for frame in frames if frame.timestamp.parse_status == "VALID"),
            invalid_rows=len(set(invalid_timestamp_rows) | set(malformed)),
            csv_present=csv_present,
            missing_image_members=len(missing_image_records),
            orphan_image_members=len(orphan_members),
            duplicate_timestamps=duplicate_rows,
            non_monotonic_source_indices=tuple(sorted(non_monotonic_source_indices)),
            malformed_rows=tuple(sorted(set(malformed))),
            invalid_timestamp_rows=tuple(sorted(set(invalid_timestamp_rows))),
            filename_mismatch_rows=tuple(filename_mismatches),
            first_valid_timestamp_ns=first_valid,
            last_valid_timestamp_ns=last_valid,
            missing_image_records=tuple(missing_image_records),
            duplicate_image_records=duplicate_image_records,
            orphan_image_records=orphan_image_records,
        )
        return tuple(frames), diagnostics

    def _load_imu_stream(self) -> tuple[tuple[EuRoCIMUSample, ...], EuRoCStreamDiagnostics]:
        rows = self._read_csv("mav0/imu0/data.csv")
        samples: list[EuRoCIMUSample] = []
        malformed: list[int] = []
        invalid_timestamp_rows: list[int] = []
        valid_timestamps: list[int] = []
        duplicate_values: set[int] = set()
        non_monotonic_rows: set[int] = set()

        for source_row, row in enumerate(rows[1:] if rows else [], start=1):
            if len(row) != 7:
                malformed.append(source_row)
                continue
            timestamp = self._parse_timestamp(row[0], source_row)
            omega = None
            accel = None
            status = "VALID"
            reason = None
            if timestamp.parsed_ns is not None:
                if timestamp.parsed_ns in valid_timestamps:
                    duplicate_values.add(timestamp.parsed_ns)
                if valid_timestamps and timestamp.parsed_ns < valid_timestamps[-1]:
                    non_monotonic_rows.add(source_row)
                valid_timestamps.append(timestamp.parsed_ns)
            else:
                invalid_timestamp_rows.append(source_row)
                status = "INVALID"
                reason = timestamp.reason
            try:
                values = [float(value) for value in row[1:]]
                if not all(np.isfinite(value) for value in values):
                    raise ValueError("non-finite IMU value")
                omega = np.asarray(values[:3], dtype=np.float64)
                accel = np.asarray(values[3:], dtype=np.float64)
            except (TypeError, ValueError):
                status = "INVALID"
                reason = reason or "Invalid IMU numeric value"
                malformed.append(source_row)

            samples.append(EuRoCIMUSample(
                timestamp=timestamp,
                source_index=source_row,
                angular_velocity_rad_s=omega,
                acceleration_m_s2=accel,
                status=status,
                reason=reason,
            ))

        diagnostics = EuRoCStreamDiagnostics(
            csv_rows=len(rows) - 1 if rows else 0,
            valid_rows=sum(sample.status == "VALID" for sample in samples),
            invalid_rows=len(set(malformed) | set(invalid_timestamp_rows)),
            duplicate_timestamps=tuple(sorted(duplicate_values)),
            non_monotonic_source_indices=tuple(sorted(non_monotonic_rows)),
            malformed_rows=tuple(sorted(set(malformed))),
            invalid_timestamp_rows=tuple(sorted(set(invalid_timestamp_rows))),
            first_valid_timestamp_ns=valid_timestamps[0] if valid_timestamps else None,
            last_valid_timestamp_ns=valid_timestamps[-1] if valid_timestamps else None,
        )
        return tuple(samples), diagnostics

    def _load_ground_truth(self) -> tuple[tuple[EuRoCSourcePose, ...], EuRoCStreamDiagnostics]:
        rows = self._read_csv("mav0/state_groundtruth_estimate0/data.csv")
        poses: list[EuRoCSourcePose] = []
        malformed: list[int] = []
        invalid_timestamp_rows: list[int] = []
        valid_timestamps: list[int] = []
        duplicate_values: set[int] = set()
        non_monotonic_rows: set[int] = set()

        for source_row, row in enumerate(rows[1:] if rows else [], start=1):
            if len(row) != 17:
                malformed.append(source_row)
                timestamp = (
                    self._parse_timestamp(row[0], source_row)
                    if row
                    else EuRoCTimestampMetadata("", None, source_row, "MISSING", reason="Timestamp field unavailable in malformed row")
                )
                if timestamp.parsed_ns is None:
                    invalid_timestamp_rows.append(source_row)
                poses.append(EuRoCSourcePose(
                    timestamp=timestamp,
                    source_index=source_row,
                    source_stream="state_groundtruth_estimate0",
                    reference_frame="R",
                    source_frame="S",
                    position_source_in_reference_m=None,
                    raw_quaternion_source_to_reference_asl_wxyz=None,
                    quaternion_source_to_reference_saru_wxyz=None,
                    status="INVALID",
                    reason=f"Expected 17 CSV fields, received {len(row)}.",
                ))
                continue
            timestamp = self._parse_timestamp(row[0], source_row)
            status = "VALID"
            reason = None
            position = None
            raw_quaternion = None
            converted_quaternion = None
            if timestamp.parsed_ns is not None:
                if timestamp.parsed_ns in valid_timestamps:
                    duplicate_values.add(timestamp.parsed_ns)
                if valid_timestamps and timestamp.parsed_ns < valid_timestamps[-1]:
                    non_monotonic_rows.add(source_row)
                valid_timestamps.append(timestamp.parsed_ns)
            else:
                invalid_timestamp_rows.append(source_row)
                status = "INVALID"
                reason = timestamp.reason
            numeric_values: list[float] = []
            try:
                numeric_values = [float(value) for value in row[1:]]
            except (TypeError, ValueError):
                status = "INVALID"
                reason = reason or "Invalid ground-truth numeric value"
                malformed.append(source_row)

            if len(numeric_values) == 16:
                position_values = np.asarray(numeric_values[:3], dtype=np.float64)
                quaternion_values = np.asarray(numeric_values[3:7], dtype=np.float64)
                if np.all(np.isfinite(position_values)):
                    position = position_values
                else:
                    status = "INVALID"
                    reason = reason or "Non-finite ground-truth position"
                    malformed.append(source_row)

                if np.all(np.isfinite(quaternion_values)):
                    raw_quaternion = quaternion_values
                    if float(np.linalg.norm(raw_quaternion)) > 1e-12:
                        converted_quaternion = asl_quaternion_to_saru_wxyz(raw_quaternion)
                    else:
                        status = "INVALID"
                        reason = reason or "Zero-norm ground-truth quaternion"
                        malformed.append(source_row)
                else:
                    status = "INVALID"
                    reason = reason or "Non-finite ground-truth quaternion"
                    malformed.append(source_row)

                if not np.all(np.isfinite(numeric_values)):
                    status = "INVALID"
                    reason = reason or "Non-finite ground-truth value"
                    malformed.append(source_row)

            poses.append(EuRoCSourcePose(
                timestamp=timestamp,
                source_index=source_row,
                source_stream="state_groundtruth_estimate0",
                reference_frame="R",
                source_frame="S",
                position_source_in_reference_m=position,
                raw_quaternion_source_to_reference_asl_wxyz=raw_quaternion,
                quaternion_source_to_reference_saru_wxyz=converted_quaternion,
                status=status,
                reason=reason,
            ))

        diagnostics = EuRoCStreamDiagnostics(
            csv_rows=len(rows) - 1 if rows else 0,
            valid_rows=sum(pose.status == "VALID" for pose in poses),
            invalid_rows=len(set(malformed) | set(invalid_timestamp_rows)),
            duplicate_timestamps=tuple(sorted(duplicate_values)),
            non_monotonic_source_indices=tuple(sorted(non_monotonic_rows)),
            malformed_rows=tuple(sorted(set(malformed))),
            invalid_timestamp_rows=tuple(sorted(set(invalid_timestamp_rows))),
            first_valid_timestamp_ns=valid_timestamps[0] if valid_timestamps else None,
            last_valid_timestamp_ns=valid_timestamps[-1] if valid_timestamps else None,
        )
        return tuple(poses), diagnostics
