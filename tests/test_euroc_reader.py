from pathlib import Path
import hashlib
import zipfile

import numpy as np
import pytest

from drone3d.datasets import EuRoCZipReader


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
    assert result.camera_frames["cam1"] == ()


def test_missing_and_orphan_image_members_are_counted(tmp_path):
    members = valid_members()
    members.pop("mav0/cam0/data/200.png")
    members["mav0/cam0/data/orphan.png"] = b"orphan"
    archive = write_zip(tmp_path / "camera_integrity.zip", members)

    result = EuRoCZipReader(archive).load_sequence()
    diagnostics = result.camera_diagnostics["cam0"]

    assert diagnostics.missing_image_members == 1
    assert diagnostics.orphan_image_members == 1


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
