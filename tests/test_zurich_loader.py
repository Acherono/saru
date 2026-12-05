from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.dataset_loader import ZurichMAVLoader
from scripts.metrics import compute_ate, compute_pairwise_scale


def test_zurich_loader_uses_image_ids_and_ground_truth_mapping():
    loader = ZurichMAVLoader(Path("data/zurich_mav"))
    samples = loader.get_sequence(max_frames=5)

    assert [sample.frame_id for sample in samples] == [1, 2, 3, 4, 5]
    assert samples[0].position_gt_valid is True
    np.testing.assert_array_equal(
        samples[0].position_gt,
        np.array([465666.057548, 5247973.646622, 469.019496], dtype=np.float64),
    )
    assert samples[0].pose_gt is None
    assert samples[0].orientation_gt_valid is False
    assert samples[0].orientation_gt_raw == {
        "omega_gt": 95.538828,
        "phi_gt": -73.283629,
        "kappa_gt": 9.170787,
    }
    assert samples[0].timestamp == 7009129.0
    assert sum(1 for sample in samples if sample.position_gt_valid) == 1
    assert all(not sample.orientation_gt_valid for sample in samples)
    assert samples[1].position_gt is None


def test_zurich_loader_exact_matches_and_missing_counts(tmp_path):
    frame_dir = tmp_path / "frames" / "MAV Images"
    frame_dir.mkdir(parents=True)
    for frame_id in range(1, 351):
        cv2.imwrite(str(frame_dir / f"{frame_id:05d}.jpg"), np.zeros((1080, 1920, 3), dtype=np.uint8))

    gt_dir = tmp_path / "ground_truth"
    gt_dir.mkdir()
    matched_ids = [1, 31, 61, 91, 121, 151, 181, 211, 241, 271, 301, 331]
    with (gt_dir / "GroundTruthAGL.csv").open("w", encoding="utf-8", newline="") as handle:
        handle.write("imgid,x_gt,y_gt,z_gt,omega_gt,phi_gt,kappa_gt,x_gps,y_gps,z_gps\n")
        for frame_id in matched_ids:
            handle.write(f"{frame_id},{465000+frame_id},{5247000+frame_id},{400+frame_id},10,-20,30,0,0,0\n")
    (gt_dir / "GroundTruthAGM.csv").write_text(
        "Timpstemp,imgid,svid_1,svid_2,svid_3\n".join([]), encoding="utf-8"
    )

    loader = ZurichMAVLoader(tmp_path)
    samples = loader.get_sequence()

    assert [sample.frame_id for sample in samples] == list(range(1, 351))
    assert sum(sample.position_gt_valid for sample in samples) == 12
    assert sum(not sample.position_gt_valid for sample in samples) == 338


def test_zurich_loader_duplicate_agl_and_malformed_positions(tmp_path):
    gt_dir = tmp_path / "ground_truth"
    gt_dir.mkdir(parents=True)
    (gt_dir / "GroundTruthAGL.csv").write_text(
        "imgid,x_gt,y_gt,z_gt,omega_gt,phi_gt,kappa_gt,x_gps,y_gps,z_gps\n"
        "1,1,2,3,10,20,30,0,0,0\n"
        "1,1,2,3,10,20,30,0,0,0\n"
        "2,1,2,4,10,20,30,0,0,0\n"
        "2,9,2,4,10,20,30,0,0,0\n"
        "3,nan,2,3,10,20,30,0,0,0\n",
        encoding="utf-8",
    )

    loader = ZurichMAVLoader(tmp_path)

    assert loader.position_duplicate_ids == [1, 2]
    assert loader.position_duplicate_conflicts == [2]
    assert loader._gt_position_status_by_imgid[1]["status"] == "AVAILABLE"
    assert loader._gt_position_status_by_imgid[2]["status"] == "INVALID"
    assert 3 not in loader._gt_position_by_imgid


def test_zurich_loader_timestamp_duplicates_and_regressions(tmp_path):
    gt_dir = tmp_path / "ground_truth"
    gt_dir.mkdir(parents=True)
    (gt_dir / "GroundTruthAGM.csv").write_text(
        "Timpstemp,imgid,svid_1,svid_2,svid_3\n"
        "100,29239,1,2,3\n"
        "200,29240,1,2,3\n"
        "200,29240,1,2,3\n"
        "150,29241,1,2,3\n",
        encoding="utf-8",
    )

    loader = ZurichMAVLoader(tmp_path)

    assert loader._gt_timestamp_by_imgid[29240] == 200.0
    assert loader.timestamp_duplicate_ids == [29240]
    assert loader.timestamp_duplicate_conflicts == []
    assert len(loader.timestamp_regressions) == 1
    assert loader.timestamp_regressions[0]["imgid"] == 29241


def test_zurich_loader_timestamp_duplicate_conflict_is_invalid(tmp_path):
    gt_dir = tmp_path / "ground_truth"
    gt_dir.mkdir(parents=True)
    (gt_dir / "GroundTruthAGM.csv").write_text(
        "Timpstemp,imgid,svid_1,svid_2,svid_3\n"
        "100,29240,1,2,3\n"
        "101,29240,1,2,3\n",
        encoding="utf-8",
    )

    loader = ZurichMAVLoader(tmp_path)

    assert loader.timestamp_duplicate_ids == [29240]
    assert loader.timestamp_duplicate_conflicts == [29240]
    assert 29240 not in loader._gt_timestamp_by_imgid


def test_zurich_loader_calibration_dimensions_and_raw_distortion(tmp_path):
    frame_dir = tmp_path / "frames" / "MAV Images"
    calib_dir = tmp_path / "frames" / "MAV Images Calib"
    calibration_dir = tmp_path / "calibration"
    frame_dir.mkdir(parents=True)
    calib_dir.mkdir(parents=True)
    calibration_dir.mkdir(parents=True)
    cv2.imwrite(str(frame_dir / "00001.jpg"), np.zeros((1080, 1920, 3), dtype=np.uint8))
    cv2.imwrite(str(calib_dir / "Calibration_Image_01.png"), np.zeros((1080, 1920, 3), dtype=np.uint8))
    np.savez(
        calibration_dir / "calibration_data.npz",
        intrinsic_matrix=np.eye(3, dtype=np.float64),
        distCoeff=np.array([[-0.28, 0.11, -0.001, 0.0001, -0.027]], dtype=np.float64),
    )

    loader = ZurichMAVLoader(tmp_path)
    sample = loader.get_sequence()[0]

    assert sample.calibration_available is True
    assert sample.calibration_status == "AVAILABLE"
    np.testing.assert_array_equal(
        sample.calibration.distortion_coefficients,
        np.array([[-0.28, 0.11, -0.001, 0.0001, -0.027]], dtype=np.float64),
    )


def test_effective_intrinsics_resize_numerics_and_original_immutability(tmp_path):
    frame_dir = tmp_path / "frames" / "MAV Images"
    calib_dir = tmp_path / "frames" / "MAV Images Calib"
    calibration_dir = tmp_path / "calibration"
    frame_dir.mkdir(parents=True)
    calib_dir.mkdir(parents=True)
    calibration_dir.mkdir(parents=True)
    cv2.imwrite(str(frame_dir / "00001.jpg"), np.zeros((1080, 1920, 3), dtype=np.uint8))
    cv2.imwrite(str(calib_dir / "Calibration_Image_01.png"), np.zeros((1080, 1920, 3), dtype=np.uint8))
    k_original = np.array([[893.3901081378665, 0.0, 951.1310042974931], [0.0, 898.3264861625313, 555.1335007742958], [0.0, 0.0, 1.0]], dtype=np.float64)
    distortion = np.array([-0.2805251302544365, 0.1158064134556822, -0.0009843367849156311, 0.0001584792476978901, -0.027021503433937236], dtype=np.float64)
    np.savez(calibration_dir / "calibration_data.npz", intrinsic_matrix=k_original, distCoeff=distortion.reshape(1, 5))

    loader = ZurichMAVLoader(tmp_path)
    original_sample = loader.get_sequence(max_frames=1)[0]
    resized_sample = loader.get_sequence(max_frames=1, target_size=(384, 288))[0]

    assert original_sample.calibration.transformation == "NONE"
    assert resized_sample.calibration.transformation == "ANISOTROPIC_RESIZE"
    assert resized_sample.calibration.original_width == 1920
    assert resized_sample.calibration.original_height == 1080
    assert resized_sample.calibration.effective_width == 384
    assert resized_sample.calibration.effective_height == 288
    assert resized_sample.calibration.scale_x == pytest.approx(384 / 1920)
    assert resized_sample.calibration.scale_y == pytest.approx(288 / 1080)

    k_effective = resized_sample.calibration.effective_intrinsics
    np.testing.assert_allclose(k_effective, np.diag([384 / 1920, 288 / 1080, 1.0]) @ k_original, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(resized_sample.calibration.original_intrinsics, k_original)
    np.testing.assert_array_equal(resized_sample.calibration.distortion_coefficients, distortion.reshape(1, 5))

    point_camera = np.array([1.2, -0.4, 3.0], dtype=np.float64)
    original_h = k_original @ point_camera
    original_pixel = original_h[:2] / original_h[2]
    resized_expected = np.array([original_pixel[0] * (384 / 1920), original_pixel[1] * (288 / 1080)])
    effective_h = k_effective @ point_camera
    effective_pixel = effective_h[:2] / effective_h[2]
    np.testing.assert_allclose(effective_pixel, resized_expected, rtol=1e-12, atol=1e-12)

    # Repeated calls must not mutate the shared original calibration.
    another = loader.get_sequence(max_frames=1, target_size=(512, 256))[0]
    np.testing.assert_array_equal(loader._calibration.original_intrinsics, k_original)
    assert another.calibration.original_intrinsics is not another.calibration.effective_intrinsics


def test_resize_records_no_crop_or_padding(tmp_path):
    frame_dir = tmp_path / "frames" / "MAV Images"
    calib_dir = tmp_path / "frames" / "MAV Images Calib"
    calibration_dir = tmp_path / "calibration"
    frame_dir.mkdir(parents=True)
    calib_dir.mkdir(parents=True)
    calibration_dir.mkdir(parents=True)
    cv2.imwrite(str(frame_dir / "00001.jpg"), np.zeros((1080, 1920, 3), dtype=np.uint8))
    cv2.imwrite(str(calib_dir / "Calibration_Image_01.png"), np.zeros((1080, 1920, 3), dtype=np.uint8))
    np.savez(calibration_dir / "calibration_data.npz", intrinsic_matrix=np.eye(3), distCoeff=np.zeros((1, 5)))

    sample = ZurichMAVLoader(tmp_path).get_sequence(max_frames=1, target_size=(384, 288))[0]

    assert sample.calibration.transformation in {"ANISOTROPIC_RESIZE", "DIRECT_RESIZE"}
    assert "CROP" not in sample.calibration.transformation
    assert "PADDING" not in sample.calibration.transformation
    assert sample.calibration.status == "AVAILABLE"


@pytest.mark.parametrize("target_size", [(0, 288), (384, 0), (-1, 288), (384, 288.5), True])
def test_invalid_target_size_rejected(tmp_path, target_size):
    frame_dir = tmp_path / "frames" / "MAV Images"
    frame_dir.mkdir(parents=True)
    cv2.imwrite(str(frame_dir / "00001.jpg"), np.zeros((1080, 1920, 3), dtype=np.uint8))

    loader = ZurichMAVLoader(tmp_path)
    with pytest.raises(ValueError, match="positive integer"):
        loader.get_sequence(max_frames=1, target_size=target_size)


def test_position_metric_names_scale_and_frame_ids_are_explicit():
    pred = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    gt = 2.0 * pred

    direct = compute_ate(gt, pred, align=False, frame_ids=[1, 31, 61])
    rigid = compute_ate(gt, pred, align=True, with_scale=False, frame_ids=[1, 31, 61])
    sim3 = compute_ate(gt, pred, align=True, with_scale=True, frame_ids=[1, 31, 61])
    pairwise = compute_pairwise_scale(gt, pred, frame_ids=[1, 31, 61])

    assert direct["metric_name"] == "Direct position error"
    assert rigid["metric_name"] == "Rigidly aligned position ATE"
    assert sim3["metric_name"] == "Sim(3)-aligned position ATE"
    assert sim3["matched_frame_ids"] == [1, 31, 61]
    assert sim3["scale_direction"] == "ground_truth ~= scale * prediction"
    assert pairwise["metric_name"] == "Position pairwise scale diagnostic"
    assert pairwise["scale_direction"] == "ground_truth_distance ~= scale * prediction_distance"
    assert pairwise["mathematical_definition"].startswith("least_squares scale")

    payload = json.dumps({"sim3": sim3, "pairwise": pairwise})
    loaded = json.loads(payload)
    assert loaded["sim3"]["matched_frame_ids"] == [1, 31, 61]
    assert loaded["sim3"]["scale_direction"] == "ground_truth ~= scale * prediction"
    assert loaded["pairwise"]["scale_direction"] == "ground_truth_distance ~= scale * prediction_distance"


def test_invalid_position_metric_schema_is_consistent():
    gt = np.zeros((2, 3), dtype=np.float64)
    pred = np.zeros((2, 3), dtype=np.float64)

    ate = compute_ate(gt, pred, align=True, frame_ids=[1, 2])
    pairwise = compute_pairwise_scale(gt, pred, frame_ids=[1, 2])

    for metric in (ate, pairwise):
        for key in (
            "metric_name",
            "mathematical_definition",
            "alignment_method",
            "matched_position_count",
            "matched_frame_ids",
            "excluded_invalid_count",
            "scale_value",
            "scale_direction",
            "availability_status",
            "invalid_reason",
            "scientific_limitations",
        ):
            assert key in metric


def test_sim3_alignment_recovers_known_scale_and_translation():
    pred = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    scale = 2.5
    translation = np.array([10.0, -5.0, 2.0], dtype=np.float64)
    gt = scale * (pred @ rot.T) + translation

    metrics = compute_ate(gt, pred, align=True, with_scale=True)

    np.testing.assert_allclose(metrics["sim3_scale"], scale, rtol=1e-3, atol=1e-3)
    assert metrics["ate_rmse"] < 1e-6
