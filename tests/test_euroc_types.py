from pathlib import Path

import numpy as np
import pytest

from drone3d.datasets import (
    EuRoCCameraCalibration,
    EuRoCCameraFrame,
    EuRoCDerivedCameraPose,
    EuRoCGroundTruthPose,
    EuRoCIMUCalibration,
    EuRoCIMUSample,
    EuRoCIntegrityDiagnostics,
    EuRoCSequenceMetadata,
    EuRoCSensorExtrinsic,
    EuRoCStereoSync,
    EuRoCTimestampMetadata,
    EuRoCTUMPose,
)
from scripts.dataset_loader import FrameSample


def valid_timestamp():
    return EuRoCTimestampMetadata(
        raw_token="1403636579763555584",
        parsed_ns=1403636579763555584,
        source_row=1,
        parse_status="VALID",
    )


def valid_calibration(camera_name="cam0"):
    return EuRoCCameraCalibration(
        camera_name=camera_name,
        original_intrinsics=np.array([[458.654, 0.0, 367.215], [0.0, 457.296, 248.375], [0.0, 0.0, 1.0]], dtype=np.float64),
        effective_intrinsics=None,
        distortion_coefficients=np.array([-0.28340811, 0.07395907, 0.00019359, 0.0000176187114], dtype=np.float64),
        distortion_model="radial-tangential",
        original_width=752,
        original_height=480,
        effective_width=None,
        effective_height=None,
        extrinsic_body_from_camera=np.eye(4),
        source="sensor.yaml",
        status="AVAILABLE",
    )


def valid_extrinsic(source="C0", destination="B"):
    return EuRoCSensorExtrinsic(
        source_frame=source,
        destination_frame=destination,
        transform_destination_from_source=np.eye(4),
        source="sensor.yaml",
        status="AVAILABLE",
    )


def test_positive_and_negative_infinity_rejection():
    intrinsics = np.array([[458.0, 0.0, 367.0], [0.0, 457.0, 248.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    for invalid_value in (np.inf, -np.inf):
        intrinsics[0, 0] = invalid_value
        with pytest.raises(ValueError, match="NaN|Inf"):
            EuRoCCameraCalibration("cam0", intrinsics, None, np.zeros(4), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")


def test_timestamp_metadata_preserves_raw_invalid_and_integrity_states():
    valid = valid_timestamp()
    assert valid.parsed_ns == 1403636579763555584
    assert valid.raw_token == "1403636579763555584"

    duplicate = EuRoCTimestampMetadata("100", 100, 3, "VALID", ("DUPLICATE",))
    assert duplicate.parse_status == "VALID"
    assert duplicate.integrity_flags == ("DUPLICATE",)

    invalid = EuRoCTimestampMetadata("bad", None, 4, "INVALID_SYNTAX", reason="not an integer")
    assert invalid.parsed_ns is None
    assert invalid.reason == "not an integer"

    missing = EuRoCTimestampMetadata("", None, 5, "MISSING", reason="missing field")
    assert missing.parsed_ns is None


def test_sequence_and_camera_frame_construction_is_lazy():
    sequence = EuRoCSequenceMetadata("MH_01_easy", "machine_hall", Path("data/euroc/mh01.zip"), "zip")
    assert sequence.name == "MH_01_easy"

    calibration = valid_calibration()
    frame = EuRoCCameraFrame(
        camera_name="cam0",
        source_index=0,
        timestamp=valid_timestamp(),
        archive_path=sequence.archive_path,
        archive_member="mav0/cam0/data/1403636579763555584.png",
        image_path=None,
        original_width=752,
        original_height=480,
        calibration=calibration,
    )
    assert frame.image_path is None
    assert frame.archive_member.endswith(".png")


def test_calibration_defensive_copy_and_read_only():
    intrinsics = np.eye(3)
    distortion = np.zeros(4)
    calibration = valid_calibration()

    intrinsics[0, 0] = 999.0
    distortion[:] = 99.0
    np.testing.assert_array_equal(calibration.original_intrinsics, np.array([[458.654, 0.0, 367.215], [0.0, 457.296, 248.375], [0.0, 0.0, 1.0]]))
    np.testing.assert_array_equal(calibration.distortion_coefficients, np.array([-0.28340811, 0.07395907, 0.00019359, 0.0000176187114]))
    assert not calibration.original_intrinsics.flags.writeable
    assert not calibration.distortion_coefficients.flags.writeable


def test_invalid_calibration_shapes_and_values():
    with pytest.raises(ValueError, match="shape"):
        EuRoCCameraCalibration("cam0", np.eye(2), None, np.zeros(4), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")
    with pytest.raises(ValueError, match="NaN|Inf"):
        EuRoCCameraCalibration("cam0", np.array([[np.nan, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]), None, np.zeros(4), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")


def test_sensor_extrinsic_invalid_shape_and_read_only():
    extrinsic = valid_extrinsic()
    assert not extrinsic.transform_destination_from_source.flags.writeable

    with pytest.raises(ValueError, match="shape"):
        EuRoCSensorExtrinsic("C0", "B", np.eye(3), "sensor.yaml", "AVAILABLE")
    with pytest.raises(ValueError, match="bottom row"):
        EuRoCSensorExtrinsic("C0", "B", np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]], dtype=float), "sensor.yaml", "AVAILABLE")

    unavailable = EuRoCSensorExtrinsic("C0", "B", None, "sensor.yaml", "UNAVAILABLE", "Extrinsic missing")
    assert unavailable.transform_destination_from_source is None
    assert unavailable.reason == "Extrinsic missing"


def test_imu_sample_vectors_and_imu_calibration():
    omega = np.array([0.1, -0.2, 0.3])
    accel = np.array([9.8, 0.1, -0.2])
    sample = EuRoCIMUSample(valid_timestamp(), 7, omega, accel, "VALID")
    omega[:] = 100.0
    accel[:] = 100.0
    np.testing.assert_array_equal(sample.angular_velocity_rad_s, [0.1, -0.2, 0.3])
    np.testing.assert_array_equal(sample.acceleration_m_s2, [9.8, 0.1, -0.2])

    imu_calibration = EuRoCIMUCalibration(valid_extrinsic("I", "B"), 200.0, {"gyroscope_noise_density": 1.0}, {"accelerometer_noise_density": 2.0}, "sensor.yaml", "AVAILABLE")
    assert imu_calibration.nominal_frequency_hz == 200.0

    caller_gyro = {"gyroscope_noise_density": 1.0}
    caller_accel = {"accelerometer_noise_density": 2.0}
    immutable = EuRoCIMUCalibration(valid_extrinsic("I", "B"), 200.0, caller_gyro, caller_accel, "sensor.yaml", "AVAILABLE")
    caller_gyro["gyroscope_noise_density"] = 99.0
    caller_accel["accelerometer_noise_density"] = 99.0
    assert immutable.gyroscope_noise_parameters["gyroscope_noise_density"] == 1.0
    assert immutable.accelerometer_noise_parameters["accelerometer_noise_density"] == 2.0
    with pytest.raises(TypeError):
        immutable.gyroscope_noise_parameters["gyroscope_noise_density"] = 100.0
    with pytest.raises(ValueError, match="Unsupported gyroscope_noise_parameters"):
        EuRoCIMUCalibration(valid_extrinsic("I", "B"), 200.0, {"unknown": 1.0}, None, "sensor.yaml", "AVAILABLE")


def test_ground_truth_pose_defensive_copy_quaternion_and_unavailable_values():
    position = np.array([1.0, 2.0, 3.0])
    quaternion = np.array([1.0, 0.0, 0.0, 0.0])
    pose = EuRoCGroundTruthPose(valid_timestamp(), 12, position, quaternion, "state_groundtruth_estimate0", "VALID")
    position[:] = 99.0
    quaternion[:] = 99.0
    np.testing.assert_array_equal(pose.position_R_in_B_m, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(pose.quaternion_RB_wxyz, [1.0, 0.0, 0.0, 0.0])
    assert not pose.pose_RB.flags.writeable

    unavailable = EuRoCGroundTruthPose(valid_timestamp(), 13, None, None, "state_groundtruth_estimate0", "UNAVAILABLE", "GT missing")
    assert unavailable.status == "UNAVAILABLE"


def test_gt_supplied_pose_must_match_position_and_quaternion():
    timestamp = valid_timestamp()
    position = np.array([1.0, 0.0, 0.0])
    quaternion = np.array([1.0, 0.0, 0.0, 0.0])
    derived = EuRoCGroundTruthPose(timestamp, 0, position, quaternion, "state_groundtruth_estimate0", "VALID")

    inconsistent = np.eye(4)
    inconsistent[0, 3] = 99.0
    with pytest.raises(ValueError, match="inconsistent"):
        EuRoCGroundTruthPose(timestamp, 0, position, quaternion, "state_groundtruth_estimate0", "VALID", pose_RB=inconsistent)


def test_invalid_quaternion_and_pose_arrays():
    with pytest.raises(ValueError, match="shape"):
        EuRoCGroundTruthPose(valid_timestamp(), 0, np.zeros(3), np.zeros(3), "state_groundtruth_estimate0", "VALID")
    with pytest.raises(ValueError, match="norm"):
        EuRoCGroundTruthPose(valid_timestamp(), 0, np.zeros(3), np.zeros(4), "state_groundtruth_estimate0", "VALID")


def test_supplied_derived_camera_pose_must_match_composition():
    timestamp = valid_timestamp()
    gt = EuRoCGroundTruthPose(timestamp, 0, np.array([1.0, 2.0, 3.0]), np.array([1.0, 0.0, 0.0, 0.0]), "state_groundtruth_estimate0", "VALID")
    extrinsic = EuRoCSensorExtrinsic("C0", "B", np.array([[1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0, 0.2], [0.0, 0.0, 1.0, 0.3], [0.0, 0.0, 0.0, 1.0]]), "sensor.yaml", "AVAILABLE")

    derived = EuRoCDerivedCameraPose(timestamp.parsed_ns, "cam0", None, gt, extrinsic, "T_RC0 = T_RB @ T_BC0", "VALID")
    assert derived.pose_RC is not None

    inconsistent = np.eye(4)
    inconsistent[0, 3] = 99.0
    with pytest.raises(ValueError, match="inconsistent"):
        EuRoCDerivedCameraPose(timestamp.parsed_ns, "cam0", inconsistent, gt, extrinsic, "T_RC0 = T_RB @ T_BC0", "VALID")


def test_derived_camera_pose_tum_and_stereo_types():
    extrinsic = valid_extrinsic()
    gt = EuRoCGroundTruthPose(valid_timestamp(), 0, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), "state_groundtruth_estimate0", "VALID")
    derived = EuRoCDerivedCameraPose(1403636579763555584, "cam0", np.eye(4), gt, extrinsic, "T_RC0 = T_RB @ T_BC0", "VALID")
    assert not derived.pose_RC.flags.writeable

    tum = EuRoCTUMPose(valid_timestamp(), 0, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), None, "NUMERICALLY_MATCHED_CAM0_NOT_INDEPENDENTLY_DOCUMENTED")
    assert tum.pose_RC0 is None

    with pytest.raises(ValueError, match="both be available"):
        EuRoCTUMPose(valid_timestamp(), 1, np.zeros(3), None, None, "UNVERIFIED")

    stereo = EuRoCStereoSync(10, None, 1403636579763555584, None, None, "UNMATCHED_CAM1")
    assert stereo.cam1_source_index is None


def test_exact_stereo_match_requires_zero_residual():
    with pytest.raises(ValueError, match="residual_ns equal to zero"):
        EuRoCStereoSync(10, 12, 100, 100, None, "EXACT_MATCH")


def test_effective_calibration_dimension_and_distortion_validation():
    intrinsics = np.array([[458.654, 0.0, 367.215], [0.0, 457.296, 248.375], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="effective_intrinsics require"):
        EuRoCCameraCalibration("cam0", intrinsics, intrinsics, np.zeros(4), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")
    with pytest.raises(ValueError, match="distortion_coefficients must have shape"):
        EuRoCCameraCalibration("cam0", intrinsics, None, np.zeros(5), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")
    with pytest.raises(ValueError, match="NaN|Inf"):
        EuRoCCameraCalibration("cam0", intrinsics, None, np.array([0.1, np.inf, 0.0, 0.0]), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")
    out_of_bounds = intrinsics.copy()
    out_of_bounds[0, 2] = 800.0
    with pytest.raises(ValueError, match="outside original"):
        EuRoCCameraCalibration("cam0", out_of_bounds, None, np.zeros(4), "radial-tangential", 752, 480, None, None, np.eye(4), "sensor.yaml", "AVAILABLE")


def test_tum_pose_consistency_and_unavailable_values():
    position = np.array([1.0, 2.0, 3.0])
    quaternion = np.array([0.0, 0.0, 0.0, 1.0])
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = position

    tum = EuRoCTUMPose(valid_timestamp(), 0, position, quaternion, pose, "NUMERICALLY_MATCHED_CAM0_NOT_INDEPENDENTLY_DOCUMENTED", "VALID")
    assert tum.pose_RC0 is not None

    inconsistent = pose.copy()
    inconsistent[0, 3] = 99.0
    with pytest.raises(ValueError, match="inconsistent"):
        EuRoCTUMPose(valid_timestamp(), 0, position, quaternion, inconsistent, "NUMERICALLY_MATCHED_CAM0_NOT_INDEPENDENTLY_DOCUMENTED", "VALID")


def test_stereo_exact_match_and_unmatched_validation():
    stereo = EuRoCStereoSync(10, 12, 100, 100, 0, "EXACT_MATCH")
    assert stereo.residual_ns == 0

    with pytest.raises(ValueError, match="equal"):
        EuRoCStereoSync(10, 12, 100, 101, 1, "EXACT_MATCH")
    with pytest.raises(ValueError, match="residual_ns equal"):
        EuRoCStereoSync(10, 12, 100, 100, 1, "EXACT_MATCH")
    with pytest.raises(ValueError, match="residual_ns"):
        EuRoCStereoSync(10, None, 100, None, 1, "UNMATCHED_CAM1")


def test_integrity_diagnostics_and_frame_sample_compatibility():
    diagnostics = EuRoCIntegrityDiagnostics((1,), (2,), (3,), (4,), (5,), (6,))
    assert diagnostics.invalid_rows == (3,)

    sample = FrameSample(frame_id=1, image_path=Path("frame.jpg"))
    assert sample.frame_id == 1
