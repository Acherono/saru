from importlib import import_module
from pathlib import Path
import hashlib
import zipfile

import numpy as np
import pytest

from drone3d.datasets import (
    EuRoCSourcePose,
    EuRoCSourceRow,
    EuRoCZipReader,
    asl_quaternion_to_saru_wxyz,
)
from drone3d.geometry import quaternion_to_rotation_matrix


CAM0_SENSOR = """# General sensor definitions.
sensor_type: camera
comment: VI-Sensor cam0
T_BS:
  cols: 4
  rows: 4
  data: [1.0, 0.0, 0.0, 0.1,
         0.0, 1.0, 0.0, 0.2,
         0.0, 0.0, 1.0, 0.3,
         0.0, 0.0, 0.0, 1.0]
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [458.654, 457.296, 367.215, 248.375]
distortion_model: radial-tangential
distortion_coefficients: [-0.28340811, 0.07395907, 0.00019359, 0.0000176187114]
"""

CAM1_SENSOR = """# General sensor definitions.
sensor_type: camera
comment: VI-Sensor cam1
T_BS:
  cols: 4
  rows: 4
  data: [1.0, 0.0, 0.0, -0.0198435579556,
         0.0, 1.0, 0.0, 0.0453689425024,
         0.0, 0.0, 1.0, 0.00786212447038,
         0.0, 0.0, 0.0, 1.0]
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [457.587, 456.134, 379.999, 255.238]
distortion_model: radial-tangential
distortion_coefficients: [-0.28368365, 0.07451284, -0.00010473, -0.00003555907]
"""

IMU_SENSOR = """sensor_type: imu
T_BS:
  cols: 4
  rows: 4
  data: [1.0, 0.0, 0.0, 0.0,
         0.0, 1.0, 0.0, 0.0,
         0.0, 0.0, 1.0, 0.0,
         0.0, 0.0, 0.0, 1.0]
rate_hz: 200
gyroscope_noise_density: 1.6968e-04
gyroscope_random_walk: 1.9393e-05
accelerometer_noise_density: 2.0000e-3
accelerometer_random_walk: 3.0000e-3
"""


def write_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member, content in members.items():
            archive.writestr(member, content)
    return path


def valid_members():
    cam0_csv = (
        "#timestamp [ns],filename\n"
        "100,100.png\n"
        "200,200.png\n"
    )
    cam1_csv = (
        "#timestamp [ns],filename\n"
        "100,100.png\n"
        "300,300.png\n"
    )
    imu_csv = (
        "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n"
        "50,0.1,0.2,0.3,9.8,0.0,0.0\n"
        "100,0.2,0.3,0.4,9.8,0.1,0.0\n"
        "150,0.3,0.4,0.5,9.8,0.2,0.0\n"
    )
    gt_csv = (
        "#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z,v_RS_R_x,v_RS_R_y,v_RS_R_z,b_w_RS_S_x,b_w_RS_S_y,b_w_RS_S_z,b_a_RS_S_x,b_a_RS_S_y,b_a_RS_S_z\n"
        "100,1.0,2.0,3.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0\n"
        "200,1.1,2.1,3.1,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0\n"
    )
    return {
        "mav0/cam0/data.csv": cam0_csv.encode(),
        "mav0/cam1/data.csv": cam1_csv.encode(),
        "mav0/imu0/data.csv": imu_csv.encode(),
        "mav0/state_groundtruth_estimate0/data.csv": gt_csv.encode(),
        "mav0/cam0/sensor.yaml": CAM0_SENSOR.encode(),
        "mav0/cam1/sensor.yaml": CAM1_SENSOR.encode(),
        "mav0/imu0/sensor.yaml": IMU_SENSOR.encode(),
        "mav0/cam0/data/100.png": b"cam0-100",
        "mav0/cam0/data/200.png": b"cam0-200",
        "mav0/cam1/data/100.png": b"cam1-100",
        "mav0/cam1/data/300.png": b"cam1-300",
    }


def set_camera_records(members, camera_name, records, image_filenames=None):
    prefix = f"mav0/{camera_name}/data/"
    for member in tuple(members):
        if member.startswith(prefix) and member.endswith(".png"):
            members.pop(member)

    csv_rows = ["#timestamp [ns],filename"]
    csv_rows.extend(f"{timestamp},{filename}" for timestamp, filename in records)
    members[f"mav0/{camera_name}/data.csv"] = ("\n".join(csv_rows) + "\n").encode()

    filenames = image_filenames
    if filenames is None:
        filenames = tuple(filename for _, filename in records)
    for filename in filenames:
        members[f"{prefix}{filename}"] = f"{camera_name}:{filename}".encode()


def test_valid_sequence_loads_stream_counts_and_lazy_images(tmp_path):
    archive = write_zip(tmp_path / "MH_01_easy.zip", valid_members())
    before = hashlib.sha256(archive.read_bytes()).digest()

    reader = EuRoCZipReader(archive)
    result = reader.load_sequence()

    assert result.sequence.name == "MH_01_easy"
    assert result.camera_diagnostics["cam0"].csv_rows == 2
    assert result.camera_diagnostics["cam1"].csv_rows == 2
    assert result.imu_diagnostics.csv_rows == 3
    assert result.ground_truth_diagnostics.csv_rows == 2

    cam0_frame = result.camera_frames["cam0"][0]
    assert cam0_frame.timestamp.parsed_ns == 100
    assert reader.load_image_frame(cam0_frame) == b"cam0-100"

    assert hashlib.sha256(archive.read_bytes()).digest() == before


def test_missing_csv_files_are_reported_without_fabrication(tmp_path):
    members = valid_members()
    members.pop("mav0/cam1/data.csv")
    archive = write_zip(tmp_path / "missing_cam1.zip", members)

    result = EuRoCZipReader(archive).load_sequence()

    assert result.camera_diagnostics["cam1"].csv_rows == 0
    assert not result.camera_diagnostics["cam1"].csv_present
    assert result.camera_frames["cam1"] == ()
    assert result.integrity.missing_camera_csvs[0].camera_name == "cam1"
    assert result.integrity.missing_camera_csvs[0].expected_archive_member == "mav0/cam1/data.csv"


def test_missing_and_orphan_image_members_are_counted(tmp_path):
    members = valid_members()
    members.pop("mav0/cam0/data/200.png")
    members["mav0/cam0/data/orphan.png"] = b"orphan"
    archive = write_zip(tmp_path / "camera_integrity.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert diagnostics.missing_image_members == 1
    assert diagnostics.orphan_image_members == 1
    missing = diagnostics.missing_image_records[0]
    assert missing.camera_name == "cam0"
    assert missing.source_row == 2
    assert missing.raw_timestamp == "200"
    assert missing.parsed_timestamp_ns == 200
    assert missing.expected_archive_member == "mav0/cam0/data/200.png"
    assert result.integrity.missing_images == (missing,)
    assert result.integrity.invalid_timestamp_rows == ()
    assert diagnostics.orphan_image_records[0].archive_member == "mav0/cam0/data/orphan.png"


def test_missing_cam1_images_preserve_records_and_aggregate_order(tmp_path):
    members = valid_members()
    members.pop("mav0/cam0/data/200.png")
    members.pop("mav0/cam1/data/100.png")
    members.pop("mav0/cam1/data/300.png")
    archive = write_zip(tmp_path / "missing_camera_images.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    cam1_missing = result.camera_diagnostics["cam1"].missing_image_records

    assert [(record.source_row, record.raw_timestamp, record.parsed_timestamp_ns, record.expected_archive_member) for record in cam1_missing] == [
        (1, "100", 100, "mav0/cam1/data/100.png"),
        (2, "300", 300, "mav0/cam1/data/300.png"),
    ]
    assert [(record.camera_name, record.source_row) for record in result.integrity.missing_images] == [
        ("cam0", 2),
        ("cam1", 1),
        ("cam1", 2),
    ]
    stream_missing_count = sum(diagnostics.missing_image_members for diagnostics in result.camera_diagnostics.values())
    assert len(result.integrity.missing_images) == stream_missing_count == 3


def test_duplicate_image_filename_records_keep_all_source_rows(tmp_path):
    members = valid_members()
    members["mav0/cam0/data.csv"] = (
        "#timestamp [ns],filename\n"
        "100,100.png\n"
        "100,100.png\n"
        "200,200.png\n"
    ).encode()
    archive = write_zip(tmp_path / "duplicate_image_records.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert [frame.source_index for frame in result.camera_frames["cam0"]] == [1, 2, 3]
    assert len(diagnostics.duplicate_image_records) == 1
    duplicate = diagnostics.duplicate_image_records[0]
    assert duplicate.camera_name == "cam0"
    assert duplicate.archive_member == "mav0/cam0/data/100.png"
    assert [record.source_row for record in duplicate.records] == [1, 2]
    assert [record.raw_timestamp for record in duplicate.records] == ["100", "100"]
    assert result.integrity.duplicate_image_records == diagnostics.duplicate_image_records


def test_missing_images_are_separate_from_invalid_timestamps(tmp_path):
    members = valid_members()
    members["mav0/cam0/data.csv"] = (
        "#timestamp [ns],filename\n"
        "bad,100.png\n"
        "200,200.png\n"
    ).encode()
    members.pop("mav0/cam0/data/200.png")
    archive = write_zip(tmp_path / "separate_image_and_timestamp_issues.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert diagnostics.invalid_timestamp_rows == (1,)
    assert diagnostics.missing_image_members == 1
    assert [(record.source_row, record.expected_archive_member) for record in diagnostics.missing_image_records] == [
        (2, "mav0/cam0/data/200.png"),
    ]
    assert result.integrity.invalid_timestamp_rows == (EuRoCSourceRow("cam0", 1),)
    assert result.integrity.invalid_rows == (EuRoCSourceRow("cam0", 1),)
    assert result.integrity.missing_images[0].source_row == 2


def test_malformed_camera_rows_are_aggregated_without_image_confusion(tmp_path):
    members = valid_members()
    members["mav0/cam0/data.csv"] = (
        "#timestamp [ns],filename\n"
        "100,100.png\n"
        "200,200.png,extra\n"
    ).encode()
    archive = write_zip(tmp_path / "malformed_camera_row.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert diagnostics.malformed_rows == (2,)
    assert diagnostics.invalid_timestamp_rows == ()
    assert diagnostics.missing_image_members == 0
    assert result.integrity.invalid_rows == (EuRoCSourceRow("cam0", 2),)
    assert result.integrity.malformed_values == (EuRoCSourceRow("cam0", 2),)


def test_malformed_negative_duplicate_and_nonmonotonic_camera_timestamps(tmp_path):
    members = valid_members()
    members["mav0/cam0/data.csv"] = (
        "#timestamp [ns],filename\n"
        "100,100.png\n"
        "bad,bad.png\n"
        "-20,-20.png\n"
        "100,100.png\n"
        "150,150.png\n"
        "140,140.png\n"
    ).encode()
    archive = write_zip(tmp_path / "camera_bad_timestamps.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert diagnostics.csv_rows == 6
    assert diagnostics.valid_rows == 4
    assert diagnostics.invalid_rows >= 2
    assert diagnostics.duplicate_timestamps == (100,)
    assert diagnostics.non_monotonic_source_indices == (6,)


def test_imu_invalid_numeric_and_negative_timestamp_rows(tmp_path):
    members = valid_members()
    members["mav0/imu0/data.csv"] = (
        "#timestamp [ns],w_RS_S_x,w_RS_S_y,w_RS_S_z,a_RS_S_x,a_RS_S_y,a_RS_S_z\n"
        "50,0.1,0.2,0.3,9.8,0.0,0.0\n"
        "bad,0.1,0.2,0.3,9.8,0.0,0.0\n"
        "150,0.3,0.4,nan,9.8,0.2,0.0\n"
        "-10,0.1,0.2,0.3,9.8,0.0,0.0\n"
    ).encode()
    archive = write_zip(tmp_path / "imu_bad.zip", members)

    result = EuRoCZipReader(archive).load_sequence()

    assert result.imu_diagnostics.csv_rows == 4
    assert result.imu_diagnostics.valid_rows == 1
    assert result.imu_diagnostics.invalid_rows >= 3


def test_ground_truth_invalid_quaternion_and_numeric_rows(tmp_path):
    members = valid_members()
    members["mav0/state_groundtruth_estimate0/data.csv"] = (
        "#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z,v_RS_R_x,v_RS_R_y,v_RS_R_z,b_w_RS_S_x,b_w_RS_S_y,b_w_RS_S_z,b_a_RS_S_x,b_a_RS_S_y,b_a_RS_S_z\n"
        "100,1,2,3,1,0,0,0,0,0,0,0,0,0,0,0,0\n"
        "200,1,2,3,0,0,0,0,0,0,0,0,0,0,0,0,0\n"
        "300,1,2,nan,1,0,0,0,0,0,0,0,0,0,0,0,0\n"
    ).encode()
    archive = write_zip(tmp_path / "gt_bad.zip", members)

    result = EuRoCZipReader(archive).load_sequence()

    assert result.ground_truth_diagnostics.csv_rows == 3
    assert result.ground_truth_diagnostics.valid_rows == 1
    assert result.ground_truth_diagnostics.invalid_rows >= 2


def test_reader_returns_source_frame_safe_ground_truth_pose(tmp_path):
    members = valid_members()
    source_quaternion = np.array([np.sqrt(0.5), -np.sqrt(0.5), 0.0, 0.0])
    members["mav0/state_groundtruth_estimate0/data.csv"] = (
        "#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z,v_RS_R_x,v_RS_R_y,v_RS_R_z,b_w_RS_S_x,b_w_RS_S_y,b_w_RS_S_z,b_a_RS_S_x,b_a_RS_S_y,b_a_RS_S_z\n"
        "123456789,1.25,-2.5,0.75,"
        + ",".join(str(value) for value in source_quaternion)
        + ",0,0,0,0,0,0,0,0,0\n"
    ).encode()
    archive = write_zip(tmp_path / "source_pose_sequence.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    source_pose = result.ground_truth[0]
    expected_converted = asl_quaternion_to_saru_wxyz(source_quaternion)
    expected_rotation = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ])

    assert result.sequence.name == "source_pose_sequence"
    assert isinstance(source_pose, EuRoCSourcePose)
    assert source_pose.timestamp.parsed_ns == 123456789
    assert source_pose.source_index == 1
    assert source_pose.source_stream == "state_groundtruth_estimate0"
    assert (source_pose.reference_frame, source_pose.source_frame) == ("R", "S")
    np.testing.assert_array_equal(source_pose.position_source_in_reference_m, [1.25, -2.5, 0.75])
    np.testing.assert_array_equal(source_pose.raw_quaternion_source_to_reference_asl_wxyz, source_quaternion)
    np.testing.assert_allclose(source_pose.quaternion_source_to_reference_saru_wxyz, expected_converted, atol=1e-12)
    np.testing.assert_allclose(
        quaternion_to_rotation_matrix(source_pose.quaternion_source_to_reference_saru_wxyz, ordering="wxyz"),
        expected_rotation,
        atol=1e-12,
    )
    assert source_pose.physical_source_frame_identity == "UNRESOLVED"
    assert source_pose.body_frame_relationship == "UNRESOLVED"
    assert not hasattr(source_pose, "pose_RB")
    assert not hasattr(source_pose, "pose_RC")


def test_reader_invokes_quaternion_adapter_once_per_valid_quaternion(tmp_path, monkeypatch):
    reader_module = import_module("drone3d.datasets.euroc_reader")
    original_adapter = reader_module.asl_quaternion_to_saru_wxyz
    adapter_inputs = []

    def counting_adapter(quaternion):
        adapter_inputs.append(np.array(quaternion, dtype=np.float64, copy=True))
        return original_adapter(quaternion)

    monkeypatch.setattr(reader_module, "asl_quaternion_to_saru_wxyz", counting_adapter)
    result = EuRoCZipReader(write_zip(tmp_path / "adapter_call_count.zip", valid_members())).load_sequence()

    valid_source_quaternions = [pose for pose in result.ground_truth if pose.raw_quaternion_source_to_reference_asl_wxyz is not None and np.linalg.norm(pose.raw_quaternion_source_to_reference_asl_wxyz) > 1e-12]
    assert len(result.ground_truth) == len(valid_source_quaternions) == 2
    assert len(adapter_inputs) == len(valid_source_quaternions)
    assert all(pose.status == "VALID" for pose in valid_source_quaternions)


@pytest.mark.parametrize(
    ("quaternion_fields", "expected_raw"),
    [
        (("0", "0", "0", "0"), [0.0, 0.0, 0.0, 0.0]),
        (("1", "nan", "0", "0"), None),
        (("1", "inf", "0", "0"), None),
    ],
)
def test_reader_marks_invalid_ground_truth_quaternions_invalid(tmp_path, quaternion_fields, expected_raw):
    members = valid_members()
    values = ["1.25", "-2.5", "0.75", *quaternion_fields, *(["0"] * 9)]
    members["mav0/state_groundtruth_estimate0/data.csv"] = (
        "#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z,v_RS_R_x,v_RS_R_y,v_RS_R_z,b_w_RS_S_x,b_w_RS_S_y,b_w_RS_S_z,b_a_RS_S_x,b_a_RS_S_y,b_a_RS_S_z\n"
        "123456789," + ",".join(values) + "\n"
    ).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "invalid_gt_quaternion.zip", members)).load_sequence()

    pose = result.ground_truth[0]
    assert pose.status == "INVALID"
    assert pose.timestamp.parsed_ns == 123456789
    assert pose.source_index == pose.timestamp.source_row == 1
    np.testing.assert_array_equal(pose.position_source_in_reference_m, [1.25, -2.5, 0.75])
    if expected_raw is None:
        assert pose.raw_quaternion_source_to_reference_asl_wxyz is None
    else:
        np.testing.assert_array_equal(pose.raw_quaternion_source_to_reference_asl_wxyz, expected_raw)
    assert pose.quaternion_source_to_reference_saru_wxyz is None
    assert result.ground_truth_diagnostics.valid_rows == 0
    assert result.ground_truth_diagnostics.invalid_rows == 1
    assert result.ground_truth_diagnostics.malformed_rows == (1,)


def test_reader_keeps_valid_pose_values_but_marks_invalid_timestamp_row_invalid(tmp_path):
    members = valid_members()
    members["mav0/state_groundtruth_estimate0/data.csv"] = (
        "#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z,v_RS_R_x,v_RS_R_y,v_RS_R_z,b_w_RS_S_x,b_w_RS_S_y,b_w_RS_S_z,b_a_RS_S_x,b_a_RS_S_y,b_a_RS_S_z\n"
        "bad,1.25,-2.5,0.75,0.7071067811865476,-0.7071067811865476,0,0,0,0,0,0,0,0,0,0,0\n"
    ).encode()
    result = EuRoCZipReader(write_zip(tmp_path / "invalid_gt_timestamp.zip", members)).load_sequence()

    pose = result.ground_truth[0]
    assert pose.status == "INVALID"
    assert pose.timestamp.parse_status == "INVALID_SYNTAX"
    assert pose.timestamp.source_row == pose.source_index == 1
    np.testing.assert_array_equal(pose.position_source_in_reference_m, [1.25, -2.5, 0.75])
    assert pose.raw_quaternion_source_to_reference_asl_wxyz is not None
    assert pose.quaternion_source_to_reference_saru_wxyz is not None
    assert result.ground_truth_diagnostics.invalid_timestamp_rows == (1,)
    assert result.ground_truth_diagnostics.valid_rows == 0


def test_camera_stream_asymmetry_is_preserved(tmp_path):
    members = valid_members()
    cam0_csv = "#timestamp [ns],filename\n" + "".join(f"{i},cam0_{i}.png\n" for i in range(1, 1923))
    cam1_csv = "#timestamp [ns],filename\n" + "".join(f"{i},cam1_{i}.png\n" for i in range(1, 2337))
    members["mav0/cam0/data.csv"] = cam0_csv.encode()
    members["mav0/cam1/data.csv"] = cam1_csv.encode()
    members.pop("mav0/cam0/data/100.png")
    members.pop("mav0/cam0/data/200.png")
    members.pop("mav0/cam1/data/100.png")
    members.pop("mav0/cam1/data/300.png")

    archive = write_zip(tmp_path / "V2_03_difficult.zip", members)
    result = EuRoCZipReader(archive).load_sequence()

    assert len(result.camera_frames["cam0"]) == 1922
    assert len(result.camera_frames["cam1"]) == 2336


def test_lazy_image_access_does_not_extract_and_closes_zip(tmp_path):
    archive = write_zip(tmp_path / "lazy.zip", valid_members())
    result = EuRoCZipReader(archive).load_sequence()
    frame = result.camera_frames["cam0"][0]

    first = EuRoCZipReader(archive).load_image_frame(frame)
    second = EuRoCZipReader(archive).load_image_frame(frame)

    assert first == b"cam0-100"
    assert second == b"cam0-100"
    assert not any(path.is_dir() for path in tmp_path.iterdir())


def test_single_exact_stereo_match_references_both_source_frames(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "cam0_100.png")])
    set_camera_records(members, "cam1", [("100", "cam1_100.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_one_match.zip", members)).load_sequence()

    assert len(result.stereo_sync.matched_pairs) == 1
    pair = result.stereo_sync.matched_pairs[0]
    assert (pair.cam0_timestamp_ns, pair.cam1_timestamp_ns, pair.residual_ns) == (100, 100, 0)
    assert pair.cam0_frame is result.camera_frames["cam0"][0]
    assert pair.cam1_frame is result.camera_frames["cam1"][0]
    assert result.stereo_sync.unmatched_records == ()
    assert result.integrity.unmatched_stereo == ()


def test_multiple_exact_matches_are_timestamp_ordered_not_row_paired(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("20", "cam0_20.png"), ("10", "cam0_10.png")])
    set_camera_records(members, "cam1", [("10", "cam1_10.png"), ("20", "cam1_20.png")])
    archive = write_zip(tmp_path / "stereo_multiple_matches.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    repeated = EuRoCZipReader(archive).load_sequence()
    pairs = result.stereo_sync.matched_pairs

    assert [(pair.cam0_timestamp_ns, pair.cam0_source_index, pair.cam1_source_index) for pair in pairs] == [
        (10, 2, 1),
        (20, 1, 2),
    ]
    assert [frame.timestamp.parsed_ns for frame in result.camera_frames["cam0"]] == [20, 10]
    assert [frame.timestamp.parsed_ns for frame in result.camera_frames["cam1"]] == [10, 20]
    assert [pair.cam0_timestamp_ns for pair in repeated.stereo_sync.matched_pairs] == [10, 20]
    assert result.integrity.unmatched_stereo == result.stereo_sync.unmatched_records


def test_cam0_frame_without_cam1_match_is_preserved(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "cam0_100.png")])
    set_camera_records(members, "cam1", [("200", "cam1_200.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_cam0_unmatched.zip", members)).load_sequence()

    assert result.stereo_sync.matched_pairs == ()
    assert [(issue.frame.source_index, issue.frame.timestamp.parsed_ns, issue.reason) for issue in result.stereo_sync.unmatched_cam0] == [
        (1, 100, "NO_EXACT_TIMESTAMP_MATCH"),
    ]
    assert [(issue.frame.source_index, issue.frame.timestamp.parsed_ns) for issue in result.stereo_sync.unmatched_cam1] == [
        (1, 200),
    ]
    assert result.integrity.unmatched_stereo == result.stereo_sync.unmatched_records


def test_cam1_frame_without_cam0_match_is_preserved(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [])
    set_camera_records(members, "cam1", [("300", "cam1_300.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_cam1_unmatched.zip", members)).load_sequence()

    assert result.stereo_sync.unmatched_cam0 == ()
    assert [(issue.frame.camera_name, issue.frame.source_index, issue.frame.timestamp.parsed_ns) for issue in result.stereo_sync.unmatched_cam1] == [
        ("cam1", 1, 300),
    ]


def test_different_timestamps_do_not_match_or_use_tolerance(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "cam0_100.png")])
    set_camera_records(members, "cam1", [("101", "cam1_101.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_timestamp_mismatch.zip", members)).load_sequence()

    assert result.stereo_sync.matched_pairs == ()
    assert result.stereo_sync.unmatched_cam0[0].frame.timestamp.parsed_ns == 100
    assert result.stereo_sync.unmatched_cam1[0].frame.timestamp.parsed_ns == 101


def test_duplicate_cam0_timestamp_group_is_ambiguous(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "cam0_a.png"), ("100", "cam0_b.png")])
    set_camera_records(members, "cam1", [("100", "cam1_100.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_duplicate_cam0.zip", members)).load_sequence()

    group = result.stereo_sync.ambiguous_timestamp_groups[0]
    assert group.timestamp_ns == 100
    assert [frame.source_index for frame in group.cam0_frames] == [1, 2]
    assert [frame.archive_member for frame in group.cam0_frames] == ["mav0/cam0/data/cam0_a.png", "mav0/cam0/data/cam0_b.png"]
    assert [frame.source_index for frame in group.cam1_frames] == [1]
    assert result.stereo_sync.matched_pairs == ()


def test_duplicate_cam1_timestamp_group_is_ambiguous(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "cam0_100.png")])
    set_camera_records(members, "cam1", [("100", "cam1_a.png"), ("100", "cam1_b.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_duplicate_cam1.zip", members)).load_sequence()

    group = result.stereo_sync.ambiguous_timestamp_groups[0]
    assert group.timestamp_ns == 100
    assert [frame.source_index for frame in group.cam0_frames] == [1]
    assert [frame.source_index for frame in group.cam1_frames] == [1, 2]
    assert result.stereo_sync.matched_pairs == ()


def test_duplicates_in_both_cameras_are_preserved_as_one_ambiguous_group(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("100", "cam0_a.png"), ("100", "cam0_b.png")])
    set_camera_records(members, "cam1", [("100", "cam1_a.png"), ("100", "cam1_b.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_duplicates_both.zip", members)).load_sequence()

    assert result.stereo_sync.matched_pairs == ()
    assert len(result.stereo_sync.ambiguous_timestamp_groups) == 1
    group = result.stereo_sync.ambiguous_timestamp_groups[0]
    assert group.timestamp_ns == 100
    assert [frame.archive_member for frame in group.cam0_frames] == ["mav0/cam0/data/cam0_a.png", "mav0/cam0/data/cam0_b.png"]
    assert [frame.archive_member for frame in group.cam1_frames] == ["mav0/cam1/data/cam1_a.png", "mav0/cam1/data/cam1_b.png"]


def test_invalid_timestamps_are_separate_from_exact_matches(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [("invalid", "cam0_invalid.png"), ("100", "cam0_100.png")])
    set_camera_records(members, "cam1", [("-1", "cam1_negative.png"), ("100", "cam1_100.png")])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_invalid_timestamps.zip", members)).load_sequence()

    assert [(pair.cam0_timestamp_ns, pair.cam0_frame.source_index, pair.cam1_frame.source_index) for pair in result.stereo_sync.matched_pairs] == [
        (100, 2, 2),
    ]
    assert [(issue.frame.source_index, issue.frame.timestamp.raw_token, issue.reason) for issue in result.stereo_sync.invalid_timestamp_cam0] == [
        (1, "invalid", "INVALID_TIMESTAMP"),
    ]
    assert [(issue.frame.source_index, issue.frame.timestamp.raw_token, issue.reason) for issue in result.stereo_sync.invalid_timestamp_cam1] == [
        (1, "-1", "INVALID_TIMESTAMP"),
    ]


def test_sync_partitions_every_camera_frame_and_matches_integrity(tmp_path):
    members = valid_members()
    set_camera_records(members, "cam0", [
        ("100", "cam0_100.png"),
        ("200", "cam0_200_a.png"),
        ("200", "cam0_200_b.png"),
        ("bad", "cam0_bad.png"),
        ("400", "cam0_400.png"),
    ])
    set_camera_records(members, "cam1", [
        ("100", "cam1_100.png"),
        ("300", "cam1_300_a.png"),
        ("300", "cam1_300_b.png"),
        ("-1", "cam1_negative.png"),
        ("500", "cam1_500.png"),
    ])
    result = EuRoCZipReader(write_zip(tmp_path / "stereo_complete_partition.zip", members)).load_sequence()
    sync = result.stereo_sync

    categorized = [
        ("cam0", pair.cam0_frame.source_index) for pair in sync.matched_pairs
    ] + [
        ("cam1", pair.cam1_frame.source_index) for pair in sync.matched_pairs
    ]
    categorized.extend((issue.frame.camera_name, issue.frame.source_index) for issue in sync.unmatched_cam0)
    categorized.extend((issue.frame.camera_name, issue.frame.source_index) for issue in sync.unmatched_cam1)
    categorized.extend((issue.frame.camera_name, issue.frame.source_index) for issue in sync.invalid_timestamp_cam0)
    categorized.extend((issue.frame.camera_name, issue.frame.source_index) for issue in sync.invalid_timestamp_cam1)
    for group in sync.ambiguous_timestamp_groups:
        categorized.extend((frame.camera_name, frame.source_index) for frame in (*group.cam0_frames, *group.cam1_frames))

    expected = [
        (camera_name, frame.source_index)
        for camera_name in ("cam0", "cam1")
        for frame in result.camera_frames[camera_name]
    ]
    assert [group.timestamp_ns for group in sync.ambiguous_timestamp_groups] == [200, 300]
    assert sorted(categorized) == sorted(expected)
    assert len(categorized) == len(set(categorized)) == len(expected)
    assert result.integrity.unmatched_stereo == sync.unmatched_records
