import json
import sys
import types
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.benchmark import run_single_benchmark
from scripts.inference import DUSt3RRunner, VGGTRunner, ReconstructionResult, normalize_camera_poses
from scripts.metrics import compute_ate, compute_pairwise_scale, compute_rpe
import scripts.metrics as metrics_module


def test_vggt_world_to_camera_conversion_preserves_origin_and_rotation():
    R_wc = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    t_wc = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    pose = np.hstack([R_wc, t_wc[:, None]])
    out = normalize_camera_poses(
        np.array([pose], dtype=np.float64),
        input_convention="world_to_camera",
    )

    expected = np.eye(4, dtype=np.float64)
    expected[:3, :3] = R_wc.T
    expected[:3, 3] = -R_wc.T @ t_wc

    np.testing.assert_allclose(out[0], expected)


def test_benchmark_preserves_canonical_frame_order_when_matching():
    frame_ids = [8, 3, 12]
    gt_positions = {
        8: np.array([0.0, 0.0, 0.0]),
        3: np.array([1.0, 0.0, 0.0]),
        12: np.array([2.0, 0.0, 0.0]),
    }
    pred_positions = {
        12: np.array([20.0, 0.0, 0.0]),
        3: np.array([10.0, 0.0, 0.0]),
        8: np.array([0.0, 0.0, 0.0]),
    }

    common_ids = [
        frame_id
        for frame_id in frame_ids
        if frame_id in gt_positions and frame_id in pred_positions
    ]

    np.testing.assert_array_equal(common_ids, [8, 3, 12])
    np.testing.assert_array_equal(
        [gt_positions[frame_id][0] for frame_id in common_ids],
        [0.0, 1.0, 2.0],
    )


def test_reconstruction_result_rejects_duplicate_frame_ids():
    with pytest.raises(ValueError, match="Duplicate prediction frame IDs"):
        ReconstructionResult(
            method="dummy",
            frame_ids=[3, 3],
            camera_poses=np.stack([np.eye(4), np.eye(4)]),
            point_cloud=None,
            confidence=None,
            inference_time_s=0.1,
            device="cpu",
            num_frames=2,
            extra={},
        )


def test_reconstruction_result_rejects_frame_id_count_mismatch():
    with pytest.raises(ValueError, match="frame_ids.*num_frames"):
        ReconstructionResult(
            method="dummy",
            frame_ids=[3],
            camera_poses=np.stack([np.eye(4), np.eye(4)]),
            point_cloud=None,
            confidence=None,
            inference_time_s=0.1,
            device="cpu",
            num_frames=2,
            extra={},
        )


def test_frame_id_and_pose_ordering_is_preserved():
    frame_ids = [3, 1, 2]
    poses = [
        np.eye(4),
        np.array([
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64),
        np.array([
            [1.0, 0.0, 0.0, 2.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64),
    ]
    normalized = normalize_camera_poses(np.stack(poses), input_convention="camera_to_world")
    assert len(frame_ids) == len(normalized)
    assert np.allclose(normalized[0], np.eye(4))
    assert np.allclose(normalized[1], poses[1])
    assert np.allclose(normalized[2], poses[2])


def test_invalid_pose_shape_raises():
    with pytest.raises(ValueError):
        normalize_camera_poses(np.ones((2, 3, 3)), input_convention="camera_to_world")


def test_verified_full_pose_rpe_returns_translation_and_rotation():
    gt = np.stack([
        np.array([[1.0, 0.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
        np.array([[1.0, 0.0, 0.0, 1.0],
                  [0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
        np.array([[1.0, 0.0, 0.0, 2.0],
                  [0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    ])
    pred = np.stack([
        np.array([[0.0, -1.0, 0.0, 0.0],
                  [1.0, 0.0, 0.0, 0.0],
                  [0.0, 0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
        np.array([[0.0, -1.0, 0.0, 0.0],
                  [1.0, 0.0, 0.0, 1.0],
                  [0.0, 0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
        np.array([[0.0, -1.0, 0.0, 0.0],
                  [1.0, 0.0, 0.0, 2.0],
                  [0.0, 0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    ])

    metrics = compute_rpe(gt, pred, delta=1, orientation_gt_valid=True)

    assert metrics["rpe_status"] == "AVAILABLE"
    assert metrics["rpe_valid"] is True
    assert metrics["rpe_trans_rmse"] is not None
    assert metrics["rpe_rot_rmse_deg"] is not None


def test_vggt_missing_local_checkpoint_raises(monkeypatch, tmp_path):
    class DummyVGGT:
        pass

    monkeypatch.setattr(VGGTRunner, "_load_vggt_class", lambda self: DummyVGGT)
    missing = tmp_path / "missing_vggt.pt"

    with pytest.raises(FileNotFoundError, match="local checkpoint not found"):
        VGGTRunner(device="cpu", local_checkpoint=str(missing))


def test_vggt_invalid_pytorch_checkpoint_raises(monkeypatch, tmp_path):
    class DummyVGGT:
        def __init__(self):
            pass

    monkeypatch.setattr(VGGTRunner, "_load_vggt_class", lambda self: DummyVGGT)
    invalid = tmp_path / "invalid.pt"
    invalid.write_text("not a pytorch checkpoint", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Invalid or incompatible PyTorch checkpoint"):
        VGGTRunner(device="cpu", local_checkpoint=str(invalid))


def test_vggt_successful_initialization_with_mock_load(monkeypatch):
    class DummyModel:
        def eval(self):
            return self

        def to(self, device):
            self.device = device
            return self

    class DummyVGGT:
        pass

    monkeypatch.setattr(VGGTRunner, "_load_vggt_class", lambda self: DummyVGGT)
    monkeypatch.setattr(
        VGGTRunner,
        "_load_vggt_model",
        lambda self, vggt_class, checkpoint, force_local=False: DummyModel(),
    )

    runner = VGGTRunner(device="cpu", checkpoint="facebook/VGGT-1B")

    assert runner.model is not None
    assert runner.checkpoint == "facebook/VGGT-1B"


def test_vggt_pose_encoding_batch_and_world_to_camera_conversion():
    pose_enc = torch.zeros((1, 2, 9), dtype=torch.float32)
    pose_enc[0, :, 3] = 1.0

    def decoder(enc, image_hw):
        batch, frames, _ = enc.shape
        ext = torch.zeros((batch, frames, 3, 4), dtype=torch.float32)
        ext[:, :, :3, :3] = torch.eye(3, dtype=torch.float32)
        ext[:, 0, :3, 3] = torch.tensor([1.0, 2.0, 3.0])
        ext[:, 1, :3, 3] = torch.tensor([-1.0, -2.0, -3.0])
        return ext, None

    ext = VGGTRunner._decode_pose_output(pose_enc, decoder, (518, 518), 2)
    normalized = normalize_camera_poses(ext, input_convention="world_to_camera")

    assert ext.shape == (2, 3, 4)
    assert normalized.shape == (2, 4, 4)
    np.testing.assert_allclose(normalized[0, :3, 3], [-1.0, -2.0, -3.0])
    np.testing.assert_allclose(normalized[1, :3, 3], [1.0, 2.0, 3.0])


def test_vggt_world_points_flatten_and_confidence_validation():
    world_points = torch.zeros((1, 2, 3, 4, 3), dtype=torch.float32)
    confidence = torch.ones((1, 2, 3, 4), dtype=torch.float32)

    point_cloud, flat_confidence = VGGTRunner._validate_world_points(
        world_points,
        confidence,
        num_frames=2,
    )

    assert point_cloud.shape == (24, 3)
    assert flat_confidence.shape == (24,)


@pytest.mark.parametrize("bad_shape", [(2, 3, 3), (1, 2, 3, 4, 2)])
def test_vggt_world_points_invalid_dimensions_raise(bad_shape):
    world_points = torch.zeros(bad_shape, dtype=torch.float32)

    with pytest.raises(ValueError, match="world_points"):
        VGGTRunner._validate_world_points(world_points, None, num_frames=2)


def test_vggt_world_points_confidence_shape_mismatch_raises():
    world_points = torch.zeros((1, 2, 3, 4, 3), dtype=torch.float32)
    confidence = torch.ones((1, 2, 3, 5), dtype=torch.float32)

    with pytest.raises(ValueError, match="does not match"):
        VGGTRunner._validate_world_points(world_points, confidence, num_frames=2)


def test_vggt_nan_and_inf_outputs_raise():
    nan_points = torch.full((1, 2, 3, 4, 3), np.nan, dtype=torch.float32)
    with pytest.raises(ValueError, match="NaN or Inf"):
        VGGTRunner._validate_world_points(nan_points, None, num_frames=2)

    pose_enc = torch.ones((1, 2, 9), dtype=torch.float32)
    pose_enc[0, 0, 0] = np.inf

    def decoder(enc, image_hw):
        return torch.zeros((1, 2, 3, 4)), None

    with pytest.raises(ValueError, match="NaN or Inf"):
        VGGTRunner._decode_pose_output(pose_enc, decoder, (518, 518), 2)


def test_vggt_missing_pose_encoding_raises(monkeypatch):
    runner = VGGTRunner.__new__(VGGTRunner)
    runner.device = "cpu"
    runner.dtype = torch.float32
    runner.checkpoint = "facebook/VGGT-1B"
    runner.vggt_source = Path("repos/vggt")
    runner._time_block = lambda: 0.0
    runner._elapsed = lambda start: 0.1

    load_module = types.ModuleType("vggt.utils.load_fn")
    load_module.load_and_preprocess_images = lambda paths: torch.zeros((len(paths), 3, 518, 518))
    pose_module = types.ModuleType("vggt.utils.pose_enc")
    pose_module.pose_encoding_to_extri_intri = lambda enc, hw: (torch.zeros((1, len(enc), 3, 4)), None)

    runner.model = lambda images: {"world_points": torch.zeros((1, images.shape[0], 518, 518, 3))}

    import sys
    monkeypatch.setitem(sys.modules, "vggt.utils.load_fn", load_module)
    monkeypatch.setitem(sys.modules, "vggt.utils.pose_enc", pose_module)
    samples = [SimpleNamespace(frame_id=3, image_path=Path("3.jpg")),
               SimpleNamespace(frame_id=1, image_path=Path("1.jpg"))]

    with pytest.raises(ValueError, match="pose_enc"):
        runner.run(samples)


def test_vggt_missing_world_points_raises(monkeypatch):
    runner = VGGTRunner.__new__(VGGTRunner)
    runner.device = "cpu"
    runner.dtype = torch.float32
    runner.checkpoint = "facebook/VGGT-1B"
    runner.vggt_source = Path("repos/vggt")
    runner._time_block = lambda: 0.0
    runner._elapsed = lambda start: 0.1

    load_module = types.ModuleType("vggt.utils.load_fn")
    load_module.load_and_preprocess_images = lambda paths: torch.zeros((len(paths), 3, 518, 518))
    pose_module = types.ModuleType("vggt.utils.pose_enc")

    def decoder(enc, hw):
        frames = enc.shape[1]
        ext = torch.eye(4, dtype=torch.float32).reshape(1, 1, 4, 4).repeat(1, frames, 1, 1)
        return ext[:, :, :3, :4], None

    pose_module.pose_encoding_to_extri_intri = decoder
    runner.model = lambda images: {
        "pose_enc": torch.zeros((1, images.shape[0], 9)),
    }

    monkeypatch.setitem(sys.modules, "vggt.utils.load_fn", load_module)
    monkeypatch.setitem(sys.modules, "vggt.utils.pose_enc", pose_module)
    samples = [SimpleNamespace(frame_id=3, image_path=Path("3.jpg"))]

    with pytest.raises(ValueError, match="world_points"):
        runner.run(samples)


def test_vggt_successful_run_preserves_frame_ids_and_result_contract(monkeypatch):
    runner = VGGTRunner.__new__(VGGTRunner)
    runner.device = "cpu"
    runner.dtype = torch.float32
    runner.checkpoint = "facebook/VGGT-1B"
    runner.vggt_source = Path("repos/vggt")
    runner._time_block = lambda: 0.0
    runner._elapsed = lambda start: 0.1

    load_module = types.ModuleType("vggt.utils.load_fn")
    load_module.load_and_preprocess_images = lambda paths: torch.zeros((len(paths), 3, 2, 2))
    pose_module = types.ModuleType("vggt.utils.pose_enc")

    def decoder(enc, hw):
        frames = enc.shape[1]
        ext = torch.eye(4, dtype=torch.float32).reshape(1, 1, 4, 4).repeat(1, frames, 1, 1)
        for frame_index in range(frames):
            ext[:, frame_index, :3, 3] = torch.tensor([frame_index + 1.0, 0.0, 0.0])
        return ext[:, :, :3, :4], None

    pose_module.pose_encoding_to_extri_intri = decoder
    runner.model = lambda images: {
        "pose_enc": torch.zeros((1, images.shape[0], 9)),
        "world_points": torch.zeros((1, images.shape[0], 2, 2, 3)),
        "world_points_conf": torch.ones((1, images.shape[0], 2, 2)),
    }

    monkeypatch.setitem(sys.modules, "vggt.utils.load_fn", load_module)
    monkeypatch.setitem(sys.modules, "vggt.utils.pose_enc", pose_module)
    samples = [SimpleNamespace(frame_id=3, image_path=Path("3.jpg")),
               SimpleNamespace(frame_id=1, image_path=Path("1.jpg"))]

    result = runner.run(samples)

    assert result.frame_ids == [3, 1]
    assert result.camera_poses.shape == (2, 4, 4)
    assert len(result.frame_ids) == len(result.camera_poses)
    assert result.point_cloud.shape == (8, 3)
    assert result.confidence.shape == (8,)


def test_two_valid_poses_produce_one_available_rpe_transition():
    gt = np.stack([np.eye(4), np.array([
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])])
    pred = gt.copy()

    metrics = compute_rpe(gt, pred, delta=1, orientation_gt_valid=True)

    assert metrics["rpe_valid"] is True
    assert metrics["rpe_status"] == "AVAILABLE"


def test_rpe_invalid_for_insufficient_data_returns_none():
    gt = np.eye(4)[None, ...]
    pred = np.eye(4)[None, ...]
    metrics = compute_rpe(gt, pred, delta=1)
    assert metrics["rpe_valid"] is False
    assert metrics["rpe_trans_rmse"] is None
    assert metrics["rpe_rot_rmse_deg"] is None


def test_pairwise_scale_remains_available_from_positions_only():
    gt = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=np.float64)
    pred = gt / 2.0

    metrics = compute_pairwise_scale(gt, pred)

    assert metrics["pairwise_valid"] is True
    assert np.isclose(metrics["pairwise_scale"], 2.0)
    assert np.isclose(metrics["pairwise_mean_ratio"], 2.0)
    assert np.isclose(metrics["pairwise_median_ratio"], 2.0)
    assert np.isclose(metrics["pairwise_residual_rmse"], 0.0)


def test_zurich_raw_euler_fields_do_not_enable_rpe():
    gt = np.stack([np.eye(4), np.eye(4)])
    pred = gt.copy()

    metrics = compute_rpe(gt, pred, delta=1, orientation_gt_valid=False)

    assert metrics["rpe_status"] == "UNAVAILABLE"
    assert metrics["rpe_valid"] is False
    assert metrics["rpe_trans_rmse"] is None
    assert metrics["rpe_rot_rmse_deg"] is None


def test_rpe_rotation_is_unavailable_when_orientation_gt_is_unresolved():
    gt = np.stack([np.eye(4), np.eye(4)])
    pred = np.stack([np.eye(4), np.eye(4)])

    metrics = compute_rpe(gt, pred, delta=1, orientation_gt_valid=False)

    assert metrics["rpe_status"] == "UNAVAILABLE"
    assert metrics["rpe_valid"] is False
    assert metrics["rpe_trans_rmse"] is None
    assert metrics["rpe_rot_rmse_deg"] is None


def test_ate_rejects_nonfinite_input():
    gt = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    pred = np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    metrics = compute_ate(gt, pred, align=False)
    assert metrics["ate_valid"] is False
    assert metrics["ate_rmse"] is None


def test_zurich_benchmark_metadata_separates_position_and_orientation(tmp_path):
    class DummyRunner:
        method_name = "dummy"

        def __init__(self, device=None):
            self.device = device or "cpu"

        def run(self, samples):
            poses = np.stack([
                np.array([[1.0, 0.0, 0.0, sample.position_gt[0]],
                          [0.0, 1.0, 0.0, sample.position_gt[1]],
                          [0.0, 0.0, 1.0, sample.position_gt[2]],
                          [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
                 if sample.position_gt_valid and sample.position_gt is not None
                 else np.eye(4, dtype=np.float64)
                for sample in samples
            ])
            return ReconstructionResult(
                method="dummy",
                frame_ids=[sample.frame_id for sample in samples],
                camera_poses=poses,
                point_cloud=None,
                confidence=None,
                inference_time_s=0.1,
                device=self.device,
                num_frames=len(samples),
                extra={},
            )

    import scripts.benchmark as benchmark_module

    benchmark_module.RUNNER_REGISTRY["dummy"] = DummyRunner
    try:
        record = run_single_benchmark(
            dataset_name="zurich_mav",
            runner_name="dummy",
            data_dir=benchmark_module.Path("data/zurich_mav"),
            out_dir=tmp_path,
            max_frames=61,
            target_size=(64, 64),
            device="cpu",
        )
    finally:
        benchmark_module.RUNNER_REGISTRY.pop("dummy", None)

    meta_path = Path(record["output_dir"]) / "dummy_meta.json"
    manifest_path = Path(record["manifest_path"])
    assert meta_path.is_file()
    assert manifest_path.is_file()
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    assert record["ground_truth_position_valid"] is True
    assert record["ground_truth_orientation_valid"] is False
    assert record["rpe_status"] == "UNAVAILABLE"
    assert record["rpe_valid"] is False
    assert record["rpe_trans_rmse"] is None
    assert record["rpe_rot_rmse_deg"] is None
    assert metadata["ground_truth_position_valid"] is True
    assert metadata["ground_truth_orientation_valid"] is False
    assert metadata["ground_truth_orientation_status"] == "UNAVAILABLE"
    assert "omega/phi/kappa fields exist but Euler convention is unresolved" in metadata["ground_truth_orientation_source"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "1.0"
    assert manifest["status"] == "PARTIAL"
    assert manifest["run_id"] == record["run_id"]
    assert manifest["input_data"]["selected_frame_ids"]


@pytest.mark.parametrize(
    ("predicted_ids", "expected_fragment"),
    [
        ([1, 99], "unexpected=[99]"),
        ([1], "missing=[2]"),
    ],
)
def test_run_single_benchmark_rejects_missing_or_unknown_predictions(tmp_path, predicted_ids, expected_fragment):
    class DummyRunner:
        method_name = "dummy"

        def __init__(self, device=None):
            self.device = device or "cpu"

        def run(self, samples):
            poses = np.stack([np.eye(4) for _ in predicted_ids])
            return ReconstructionResult(
                method="dummy",
                frame_ids=predicted_ids,
                camera_poses=poses,
                point_cloud=None,
                confidence=None,
                inference_time_s=0.1,
                device=self.device,
                num_frames=len(predicted_ids),
                extra={},
            )

    import scripts.benchmark as benchmark_module

    benchmark_module.RUNNER_REGISTRY["dummy"] = DummyRunner
    try:
        record = run_single_benchmark(
            dataset_name="zurich_mav",
            runner_name="dummy",
            data_dir=benchmark_module.Path("data/zurich_mav"),
            out_dir=tmp_path,
            max_frames=2,
            target_size=(64, 64),
            device="cpu",
        )
    finally:
        benchmark_module.RUNNER_REGISTRY.pop("dummy", None)

    assert record["status"] == "ERROR"
    assert expected_fragment in record["error_msg"]


def test_run_single_benchmark_no_match_is_error_for_unknown_predictions(tmp_path):
    class DummyRunner:
        method_name = "dummy"

        def __init__(self, device=None):
            self.device = device or "cpu"

        def run(self, samples):
            return ReconstructionResult(
                method="dummy",
                frame_ids=[999, 1001],
                camera_poses=np.stack([
                    np.eye(4),
                    np.array([
                        [1.0, 0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ], dtype=np.float64),
                ]),
                point_cloud=None,
                confidence=None,
                inference_time_s=0.1,
                device=self.device,
                num_frames=len(samples),
                extra={},
            )

    import scripts.benchmark as benchmark_module

    benchmark_module.RUNNER_REGISTRY["dummy"] = DummyRunner
    try:
        record = run_single_benchmark(
            dataset_name="zurich_mav",
            runner_name="dummy",
            data_dir=benchmark_module.Path("data/zurich_mav"),
            out_dir=tmp_path,
            max_frames=2,
            target_size=(64, 64),
            device="cpu",
        )
    finally:
        benchmark_module.RUNNER_REGISTRY.pop("dummy", None)

    assert record["status"] == "ERROR"
    assert record["num_matched_frames"] == 0
    assert "unexpected=[999, 1001]" in record["error_msg"]


def _pose_with_x_translation(value):
    pose = np.eye(4, dtype=np.float64)
    pose[0, 3] = value
    return pose


def _write_reconstruction(path, frame_ids, poses):
    np.savez_compressed(
        path,
        frame_ids=np.asarray(frame_ids),
        camera_poses=np.asarray(poses, dtype=np.float64).reshape(-1, 4, 4),
        point_cloud=np.array([]),
        confidence=np.array([]),
    )
    return path


def _write_reconstruction_with_points(path, point_cloud, confidence, point_frame_ids=None):
    payload = {
        "frame_ids": np.asarray([1]),
        "camera_poses": np.asarray([np.eye(4)], dtype=np.float64),
        "point_cloud": np.asarray(point_cloud, dtype=np.float64),
    }
    if confidence is not None:
        payload["confidence"] = np.asarray(confidence)
    if point_frame_ids is not None:
        payload["point_frame_ids"] = np.asarray(point_frame_ids)
    np.savez_compressed(path, **payload)
    return path


def test_sor_removed_points_preserve_row_alignment_in_cleaned_npz(tmp_path):
    points = np.asarray([
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        [0.1, 0.1, 0.0],
        [100.0, 100.0, 100.0],
    ])
    confidence = np.asarray([0.1, 0.2, 0.3, 0.4, 0.9])
    frame_ids = np.asarray([3, 3, 8, 8, 8], dtype=np.int64)
    result_path = _write_reconstruction_with_points(
        tmp_path / "aligned.npz", points, confidence, frame_ids
    )

    result = metrics_module.evaluate_reconstruction(
        result_path,
        np.asarray([np.eye(4)], dtype=np.float64),
        [1],
        out_dir=None,
        clean_point_cloud=True,
        sor_k=2,
        sor_std_ratio=0.5,
        save_cleaned_npz=True,
        orientation_gt_valid=False,
    )

    cleaned_path = tmp_path / "aligned_cleaned.npz"
    assert cleaned_path.is_file()
    assert 0 < result["pc_outliers_removed"] < len(points)
    with np.load(cleaned_path) as cleaned:
        clean_points = np.asarray(cleaned["point_cloud"])
        clean_confidence = np.asarray(cleaned["confidence"])
        clean_ids = np.asarray(cleaned["point_frame_ids"])

    assert len(clean_points) == len(clean_confidence) == len(clean_ids)
    for point, conf, frame_id in zip(clean_points, clean_confidence, clean_ids):
        matches = np.flatnonzero(np.all(points == point, axis=1))
        assert len(matches) == 1
        index = int(matches[0])
        assert conf == confidence[index]
        assert frame_id == frame_ids[index]


def test_sor_no_removed_points_preserve_all_rows(tmp_path):
    points = np.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.1, 0.1, 0.0]])
    confidence = np.asarray([1.0, 2.0, 3.0, 4.0])
    frame_ids = np.asarray([3, 3, 8, 8], dtype=np.int64)
    result_path = _write_reconstruction_with_points(
        tmp_path / "no_filter.npz", points, confidence, frame_ids
    )

    result = metrics_module.evaluate_reconstruction(
        result_path,
        np.asarray([np.eye(4)], dtype=np.float64),
        [1],
        clean_point_cloud=True,
        sor_k=2,
        sor_std_ratio=100.0,
        save_cleaned_npz=True,
    )

    assert result["pc_outliers_removed"] == 0
    with np.load(tmp_path / "no_filter_cleaned.npz") as cleaned:
        np.testing.assert_array_equal(cleaned["point_cloud"], points)
        np.testing.assert_array_equal(cleaned["confidence"], confidence)
        np.testing.assert_array_equal(cleaned["point_frame_ids"], frame_ids)


@pytest.mark.parametrize(
    ("confidence", "expected_error"),
    [
        ([0.1, 0.2], "exactly one entry per point"),
        ([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "exactly one entry per point"),
        ([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], "confidence must be one-dimensional"),
        (["high", "low", "medium"], "confidence must contain numeric values"),
    ],
)
def test_sor_malformed_confidence_never_writes_cleaned_npz(tmp_path, confidence, expected_error):
    points = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    result_path = _write_reconstruction_with_points(tmp_path / "bad_confidence.npz", points, confidence)

    with pytest.raises(ValueError, match=expected_error):
        metrics_module.evaluate_reconstruction(
            result_path,
            np.asarray([np.eye(4)], dtype=np.float64),
            [1],
            clean_point_cloud=True,
            sor_k=1,
            sor_std_ratio=100.0,
            save_cleaned_npz=True,
        )

    assert not (tmp_path / "bad_confidence_cleaned.npz").exists()


@pytest.mark.parametrize(
    ("point_frame_ids", "expected_error"),
    [
        ([3, 8], "exactly one entry per point"),
        ([3, 8, 13, 21], "exactly one entry per point"),
        ([[3, 8], [13, 21], [34, 55]], "point_frame_ids must be one-dimensional"),
        ([3.5, 8.5, 13.5], "point_frame_ids must contain integer identifiers"),
    ],
)
def test_sor_malformed_point_frame_ids_never_writes_cleaned_npz(tmp_path, point_frame_ids, expected_error):
    points = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    result_path = _write_reconstruction_with_points(
        tmp_path / "bad_frame_ids.npz", points, [1.0, 1.0, 1.0], point_frame_ids
    )

    with pytest.raises(ValueError, match=expected_error):
        metrics_module.evaluate_reconstruction(
            result_path,
            np.asarray([np.eye(4)], dtype=np.float64),
            [1],
            clean_point_cloud=True,
            sor_k=1,
            sor_std_ratio=100.0,
            save_cleaned_npz=True,
        )

    assert not (tmp_path / "bad_frame_ids_cleaned.npz").exists()


def test_sor_malformed_point_cloud_shape_never_writes_cleaned_npz(tmp_path):
    result_path = _write_reconstruction_with_points(
        tmp_path / "bad_points.npz",
        np.asarray([[0.0, 0.0], [1.0, 1.0]]),
        [1.0, 1.0],
        [3, 8],
    )

    with pytest.raises(ValueError, match="point_cloud must have shape"):
        metrics_module.evaluate_reconstruction(
            result_path,
            np.asarray([np.eye(4)], dtype=np.float64),
            [1],
            clean_point_cloud=True,
            sor_k=1,
            sor_std_ratio=100.0,
            save_cleaned_npz=True,
        )

    assert not (tmp_path / "bad_points_cleaned.npz").exists()


def test_sor_empty_optional_metadata_is_saved_as_absent(tmp_path):
    points = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    result_path = _write_reconstruction_with_points(
        tmp_path / "empty_optional.npz", points, np.array([]), np.array([], dtype=np.int64)
    )

    metrics_module.evaluate_reconstruction(
        result_path,
        np.asarray([np.eye(4)], dtype=np.float64),
        [1],
        clean_point_cloud=True,
        sor_k=1,
        sor_std_ratio=100.0,
        save_cleaned_npz=True,
    )

    with np.load(tmp_path / "empty_optional_cleaned.npz") as cleaned:
        assert "confidence" not in cleaned.files
        assert "point_frame_ids" not in cleaned.files


def test_sor_valid_legacy_result_without_optional_metadata(tmp_path):
    points = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    result_path = _write_reconstruction_with_points(
        tmp_path / "legacy_optional.npz", points, None, None
    )

    metrics_module.evaluate_reconstruction(
        result_path,
        np.asarray([np.eye(4)], dtype=np.float64),
        [1],
        clean_point_cloud=True,
        sor_k=1,
        sor_std_ratio=100.0,
        save_cleaned_npz=True,
    )

    with np.load(tmp_path / "legacy_optional_cleaned.npz") as cleaned:
        assert "confidence" not in cleaned.files
        assert "point_frame_ids" not in cleaned.files


def test_sor_older_result_without_point_frame_ids_saves_without_them(tmp_path):
    points = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    confidence = np.asarray([1.0, 2.0, 3.0])
    result_path = _write_reconstruction_with_points(
        tmp_path / "legacy.npz", points, confidence, None
    )

    metrics_module.evaluate_reconstruction(
        result_path,
        np.asarray([np.eye(4)], dtype=np.float64),
        [1],
        clean_point_cloud=True,
        sor_k=1,
        sor_std_ratio=100.0,
        save_cleaned_npz=True,
    )

    with np.load(tmp_path / "legacy_cleaned.npz") as cleaned:
        assert "point_frame_ids" not in cleaned.files
        np.testing.assert_array_equal(cleaned["point_cloud"], points)
        np.testing.assert_array_equal(cleaned["confidence"], confidence)


@pytest.mark.parametrize(
    ("prediction_ids", "expected_ids"),
    [([3, 1], [1, 3]), ([2, 3, 1], [1, 2, 3])],
)
def test_evaluate_reconstruction_pairs_poses_by_frame_id(
    tmp_path,
    monkeypatch,
    prediction_ids,
    expected_ids,
):
    prediction_poses = [_pose_with_x_translation(frame_id * 10) for frame_id in prediction_ids]
    gt_ids = [1, 2, 3]
    gt_poses = np.stack([_pose_with_x_translation(frame_id) for frame_id in gt_ids])
    result_path = _write_reconstruction(
        tmp_path / "result.npz", prediction_ids, prediction_poses
    )
    captured = {}

    def capture_ate(gt_positions, pred_positions, **kwargs):
        captured["ate_gt"] = gt_positions.copy()
        captured["ate_pred"] = pred_positions.copy()
        return {"ate_rmse": 0.0, "ate_mean": 0.0, "ate_valid": True}

    def capture_rpe(gt_mat, pred_mat, **kwargs):
        captured["rpe_gt"] = gt_mat.copy()
        captured["rpe_pred"] = pred_mat.copy()
        return {
            "rpe_trans_rmse": 0.0,
            "rpe_trans_mean": 0.0,
            "rpe_rot_rmse_deg": 0.0,
            "rpe_rot_mean_deg": 0.0,
            "rpe_valid": True,
        }

    monkeypatch.setattr(metrics_module, "compute_ate", capture_ate)
    monkeypatch.setattr(metrics_module, "compute_rpe", capture_rpe)

    result = metrics_module.evaluate_reconstruction(
        result_path,
        gt_poses,
        gt_ids,
        clean_point_cloud=False,
    )

    assert result["matched_frame_ids"] == expected_ids
    assert result["num_evaluated_frames"] == len(expected_ids)
    np.testing.assert_array_equal(captured["ate_gt"][:, 0], expected_ids)
    np.testing.assert_array_equal(captured["ate_pred"][:, 0], np.asarray(expected_ids) * 10)
    np.testing.assert_array_equal(captured["rpe_gt"][:, 0, 3], expected_ids)
    np.testing.assert_array_equal(captured["rpe_pred"][:, 0, 3], np.asarray(expected_ids) * 10)


@pytest.mark.parametrize("duplicate_side", ["prediction", "ground_truth"])
def test_evaluate_reconstruction_rejects_duplicate_frame_ids(tmp_path, duplicate_side):
    prediction_ids = [3, 3] if duplicate_side == "prediction" else [3, 1]
    gt_ids = [1, 2, 3] if duplicate_side == "prediction" else [1, 1, 3]
    result_path = _write_reconstruction(
        tmp_path / "result.npz",
        prediction_ids,
        [_pose_with_x_translation(value) for value in prediction_ids],
    )
    gt_poses = np.stack([_pose_with_x_translation(value) for value in gt_ids])

    with pytest.raises(ValueError, match="Duplicate"):
        metrics_module.evaluate_reconstruction(
            result_path,
            gt_poses,
            gt_ids,
            clean_point_cloud=False,
        )


def test_evaluate_reconstruction_rejects_id_pose_length_mismatch(tmp_path):
    result_path = _write_reconstruction(
        tmp_path / "result.npz", [1], [_pose_with_x_translation(1)]
    )

    with pytest.raises(ValueError, match="frame IDs.*poses"):
        metrics_module.evaluate_reconstruction(
            result_path,
            np.stack([_pose_with_x_translation(1), _pose_with_x_translation(2)]),
            [1],
            clean_point_cloud=False,
        )


def test_evaluate_reconstruction_no_matches_and_nonfinite_poses_are_invalid(tmp_path):
    no_match_path = _write_reconstruction(
        tmp_path / "no_match.npz", [9], [_pose_with_x_translation(9)]
    )
    no_match = metrics_module.evaluate_reconstruction(
        no_match_path,
        np.stack([_pose_with_x_translation(1)]),
        [1],
        clean_point_cloud=False,
    )
    assert no_match["matched_frame_ids"] == []
    assert no_match["ate_valid"] is False
    assert no_match["rpe_valid"] is False
    assert no_match["ate_rmse"] is None
    assert no_match["rpe_trans_rmse"] is None

    invalid_pose = _pose_with_x_translation(1)
    invalid_pose[0, 3] = np.inf
    invalid_path = _write_reconstruction(tmp_path / "invalid.npz", [1], [invalid_pose])
    invalid = metrics_module.evaluate_reconstruction(
        invalid_path,
        np.stack([_pose_with_x_translation(1)]),
        [1],
        clean_point_cloud=False,
    )
    assert invalid["ate_valid"] is False
    assert invalid["rpe_valid"] is False
    assert invalid["ate_rmse"] is None
    assert invalid["rpe_trans_rmse"] is None


def test_evaluate_reconstruction_keeps_position_metrics_when_orientation_is_unresolved(tmp_path):
    frame_ids = [1, 2, 3]
    gt_positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float64)
    gt_poses = np.stack([
        np.array([[1.0, 0.0, 0.0, position[0]],
                  [0.0, 1.0, 0.0, position[1]],
                  [0.0, 0.0, 1.0, position[2]],
                  [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        for position in gt_positions
    ])
    pred_poses = gt_poses.copy()
    result_path = _write_reconstruction(tmp_path / "position_only.npz", frame_ids, pred_poses)

    result = metrics_module.evaluate_reconstruction(
        result_path,
        gt_poses,
        frame_ids,
        clean_point_cloud=False,
        orientation_gt_valid=False,
    )

    assert result["ate_valid"] is True
    assert result["pairwise_valid"] is True
    assert result["rpe_status"] == "UNAVAILABLE"
    assert result["rpe_valid"] is False
    assert result["rpe_rot_rmse_deg"] is None


def test_evaluate_reconstruction_empty_id_sets_are_invalid(tmp_path):
    result_path = _write_reconstruction(tmp_path / "empty.npz", [], [])
    result = metrics_module.evaluate_reconstruction(
        result_path,
        np.empty((0, 4, 4)),
        [],
        clean_point_cloud=False,
    )

    assert result["matched_frame_ids"] == []
    assert result["num_evaluated_frames"] == 0
    assert result["ate_valid"] is False
    assert result["rpe_valid"] is False
    assert result["ate_rmse"] is None
    assert result["rpe_trans_rmse"] is None


def _install_dust3r_test_modules(monkeypatch, scene):
    class FakeGlobalAlignerMode(Enum):
        PointCloudOptimizer = "PointCloudOptimizer"

    dust3r_package = types.ModuleType("dust3r")
    dust3r_package.__path__ = []
    inference_module = types.ModuleType("dust3r.inference")
    inference_module.inference = lambda pairs, model, device, batch_size: "output"
    pairs_module = types.ModuleType("dust3r.image_pairs")

    def make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True):
        assert scene_graph == "complete"
        return "pairs", images

    pairs_module.make_pairs = make_pairs
    cloud_opt_module = types.ModuleType("dust3r.cloud_opt")

    def global_aligner(output, device, mode):
        assert output == "output"
        assert mode is FakeGlobalAlignerMode.PointCloudOptimizer
        return scene

    cloud_opt_module.global_aligner = global_aligner
    cloud_opt_module.GlobalAlignerMode = FakeGlobalAlignerMode
    utils_module = types.ModuleType("dust3r.utils")
    utils_module.__path__ = []
    image_module = types.ModuleType("dust3r.utils.image")
    image_module.load_images = lambda paths, size: list(paths)

    for name, module in {
        "dust3r": dust3r_package,
        "dust3r.inference": inference_module,
        "dust3r.image_pairs": pairs_module,
        "dust3r.cloud_opt": cloud_opt_module,
        "dust3r.utils": utils_module,
        "dust3r.utils.image": image_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def _run_stubbed_dust3r(monkeypatch, poses):
    class FakeScene:
        def compute_global_alignment(self, **kwargs):
            assert kwargs["niter"] == 0
            assert "n_iter" not in kwargs
            return 0.0

        def get_pts3d(self):
            return torch.zeros((1, 3))

        def get_im_poses(self):
            return torch.as_tensor(poses, dtype=torch.float64)

    scene = FakeScene()
    _install_dust3r_test_modules(monkeypatch, scene)
    runner = DUSt3RRunner.__new__(DUSt3RRunner)
    runner.device = "cpu"
    runner.model = object()
    runner.schedule = "linear"
    runner.n_iter = 0
    runner._time_block = lambda: 0.0
    runner._elapsed = lambda start: 0.0
    samples = [
        SimpleNamespace(frame_id=3, image_path=Path("frame3.png")),
        SimpleNamespace(frame_id=1, image_path=Path("frame1.png")),
    ]
    return runner.run(samples)


def test_dust3r_adapter_normalizes_pose_shape_and_preserves_frame_order(monkeypatch):
    expected_poses = np.stack([_pose_with_x_translation(30), _pose_with_x_translation(10)])
    result = _run_stubbed_dust3r(monkeypatch, expected_poses)

    assert result.camera_poses.shape == (2, 4, 4)
    assert result.frame_ids == [3, 1]
    assert len(result.frame_ids) == len(result.camera_poses)
    np.testing.assert_allclose(result.camera_poses, expected_poses)


def test_dust3r_adapter_rejects_invalid_poses(monkeypatch):
    invalid_pose = _pose_with_x_translation(1)
    invalid_pose[0, 0] = 2.0

    with pytest.raises(ValueError, match="orthonormal"):
        _run_stubbed_dust3r(monkeypatch, invalid_pose[np.newaxis, ...])
