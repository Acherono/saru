from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.evaluation_manifest import (
    SCHEMA_VERSION,
    EvaluationManifest,
    create_evaluation_manifest,
    select_evaluation_samples,
    validate_evaluation_manifest_samples,
)
from scripts.experiment_manifest import ExperimentManifest


def _sample(tmp_path, frame_id, *, position=True, orientation=False, timestamp=None):
    image_path = tmp_path / f"frame_{frame_id:03d}.jpg"
    image_path.write_bytes(b"synthetic")
    return SimpleNamespace(
        frame_id=frame_id,
        image_path=image_path,
        image=np.zeros((288, 384, 3), dtype=np.uint8),
        timestamp=timestamp,
        timestamp_available=timestamp is not None,
        intrinsics=np.eye(3) if position else None,
        position_gt=np.array([1.0, 2.0, 3.0]) if position else None,
        position_gt_valid=position,
        pose_gt=np.eye(4) if orientation else None,
        orientation_gt_raw={"omega_gt": 1.0, "phi_gt": 2.0, "kappa_gt": 3.0} if orientation else None,
        orientation_gt_valid=orientation,
        annotations=None,
    )


class SyntheticLoader:
    def __init__(self, samples):
        self.samples = samples

    def get_sequence(self, max_frames=None, target_size=None):
        selected = list(self.samples)
        if max_frames is not None:
            selected = selected[:max_frames]
        return selected


def test_evaluation_manifest_creation_and_json_round_trip(tmp_path):
    samples = [_sample(tmp_path, 3), _sample(tmp_path, 1, position=False), _sample(tmp_path, 2)]
    manifest = create_evaluation_manifest(
        dataset="zurich_mav",
        dataset_sequence_path=tmp_path,
        samples=samples,
        frame_selection_policy={"policy": "ordered_input", "max_frames": None},
    )

    manifest_path = manifest.save(tmp_path / "evaluation_manifest.json")
    loaded = EvaluationManifest.load(manifest_path)

    assert loaded.to_dict() == manifest.to_dict()
    assert loaded.schema_version == SCHEMA_VERSION
    assert loaded.selected_frame_ids == [3, 1, 2]
    assert [frame.frame_id for frame in loaded.frames] == [3, 1, 2]


def test_stable_ordering_and_unique_frame_ids(tmp_path):
    loader = SyntheticLoader([_sample(tmp_path, 3), _sample(tmp_path, 1), _sample(tmp_path, 2)])

    first = select_evaluation_samples(loader, target_size=(384, 288))
    second = select_evaluation_samples(loader, target_size=(384, 288))

    assert [sample.frame_id for sample in first] == [3, 1, 2]
    assert [sample.frame_id for sample in second] == [3, 1, 2]

    duplicate_loader = SyntheticLoader([_sample(tmp_path, 1), _sample(tmp_path, 1)])
    with pytest.raises(ValueError, match="unique"):
        select_evaluation_samples(duplicate_loader)


def test_zurich_manifest_reports_sparse_position_and_scientific_limits(tmp_path):
    samples = [
        _sample(tmp_path, 1, position=True, timestamp=1000.0),
        _sample(tmp_path, 2, position=False, timestamp=None),
    ]
    manifest = create_evaluation_manifest(
        dataset="zurich_mav",
        dataset_sequence_path=tmp_path,
        samples=samples,
        frame_selection_policy={"policy": "ordered_input", "max_frames": None},
    )

    assert manifest.ground_truth_summary["position_available_frame_count"] == 1
    assert manifest.ground_truth_summary["position_missing_frame_count"] == 1
    assert manifest.ground_truth_summary["metric_scope"] == "POSITION_ONLY"
    assert manifest.ground_truth_summary["timestamp_units_epoch"] == "UNKNOWN"
    assert manifest.ground_truth_summary["vertical_datum"] == "UNVERIFIED"
    assert manifest.ground_truth_summary["orientation_rpe_available"] is False


def test_zurich_frame_manifest_preserves_status_reasons_and_calibration(tmp_path):
    sample = _sample(tmp_path, 1, position=True, timestamp=1000.0)
    sample.position_gt_status = "INVALID"
    sample.position_gt_reason = "synthetic conflicting AGL position"
    sample.timestamp_status = "INVALID"
    sample.timestamp_reason = "synthetic conflicting AGM timestamp"
    sample.orientation_gt_status = "UNAVAILABLE"
    sample.orientation_gt_reason = "Euler convention unresolved"
    sample.calibration_status = "AVAILABLE"
    sample.calibration_reason = None
    sample.original_image_width = 1920
    sample.original_image_height = 1080
    sample.effective_image_width = 384
    sample.effective_image_height = 288
    sample.calibration = SimpleNamespace(
        original_intrinsics=np.array([[893.0, 0.0, 951.0], [0.0, 898.0, 555.0], [0.0, 0.0, 1.0]]),
        effective_intrinsics=np.array([[178.6, 0.0, 190.2], [0.0, 239.4666666667, 148.0333333333], [0.0, 0.0, 1.0]]),
        distortion_coefficients=np.array([-0.28, 0.11, -0.001, 0.0001, -0.027]),
        width=384,
        height=288,
        original_width=1920,
        original_height=1080,
        effective_width=384,
        effective_height=288,
        scale_x=0.2,
        scale_y=288 / 1080,
        transformation="ANISOTROPIC_RESIZE",
    )

    manifest = create_evaluation_manifest(
        dataset="zurich_mav",
        dataset_sequence_path=tmp_path,
        samples=[sample],
        frame_selection_policy={"policy": "ordered_input", "max_frames": None},
    )
    frame = manifest.frames[0]

    assert frame.position_status == "INVALID"
    assert frame.position_reason == "synthetic conflicting AGL position"
    assert frame.timestamp_status == "INVALID"
    assert frame.timestamp_reason == "synthetic conflicting AGM timestamp"
    assert frame.orientation_status == "UNAVAILABLE"
    assert frame.original_image_width == 1920
    assert frame.effective_image_width == 384
    assert len(frame.original_intrinsics) == 3
    assert len(frame.effective_intrinsics) == 3
    assert len(frame.distortion_coefficients) == 5


def test_missing_requested_frame_id_raises_explicitly(tmp_path):
    loader = SyntheticLoader([_sample(tmp_path, 1), _sample(tmp_path, 3)])

    with pytest.raises(ValueError, match="unavailable.*2"):
        select_evaluation_samples(loader, requested_frame_ids=[1, 2, 3])


def test_missing_image_file_is_rejected(tmp_path):
    missing = SimpleNamespace(
        frame_id=7,
        image_path=tmp_path / "missing.jpg",
        image=np.zeros((10, 10, 3), dtype=np.uint8),
        timestamp=None,
        timestamp_available=False,
        intrinsics=None,
        position_gt=None,
        position_gt_valid=False,
        pose_gt=None,
        orientation_gt_valid=False,
        annotations=None,
    )

    with pytest.raises(FileNotFoundError, match="frame 7"):
        create_evaluation_manifest(
            dataset="zurich_mav",
            dataset_sequence_path=tmp_path,
            samples=[missing],
            frame_selection_policy={"policy": "first_sorted_unique_frames"},
        )


def test_missing_position_and_timestamp_ground_truth_are_recorded(tmp_path):
    sample = _sample(tmp_path, 9, position=False, timestamp=None)
    manifest = create_evaluation_manifest(
        dataset="zurich_mav",
        dataset_sequence_path=tmp_path,
        samples=[sample],
        frame_selection_policy={"policy": "first_sorted_unique_frames"},
    )

    assert manifest.missing_ground_truth["position"] == [9]
    assert manifest.missing_ground_truth["timestamp"] == [9]
    assert manifest.frames[0].position_gt_available is False
    assert manifest.frames[0].timestamp_available is False


def test_zurich_orientation_remains_unavailable_even_when_pose_field_is_present(tmp_path):
    sample = _sample(tmp_path, 4, position=True, orientation=False)
    sample.orientation_gt_raw = {"omega_gt": 10.0, "phi_gt": 20.0, "kappa_gt": 30.0}

    manifest = create_evaluation_manifest(
        dataset="zurich_mav",
        dataset_sequence_path=tmp_path,
        samples=[sample],
        frame_selection_policy={"policy": "first_sorted_unique_frames"},
    )

    assert manifest.frames[0].orientation_gt_available is False
    assert manifest.frames[0].pose_gt_available is False
    assert manifest.ground_truth_summary["orientation_rpe_available"] is False


def test_zurich_oriention_field_cannot_be_promoted_to_valid(tmp_path):
    sample = _sample(tmp_path, 5, position=True, orientation=True)

    with pytest.raises(ValueError, match="Zurich MAV orientation ground truth"):
        create_evaluation_manifest(
            dataset="zurich_mav",
            dataset_sequence_path=tmp_path,
            samples=[sample],
            frame_selection_policy={"policy": "first_sorted_unique_frames"},
        )


def test_auair_pose_metrics_remain_unavailable(tmp_path):
    sample = _sample(tmp_path, 1, position=False, orientation=False)
    manifest = create_evaluation_manifest(
        dataset="auair",
        dataset_sequence_path=tmp_path,
        samples=[sample],
        frame_selection_policy={"policy": "filename_sorted_sequence_index"},
    )

    assert manifest.ground_truth_summary["pose_metrics_available"] is False
    assert manifest.missing_ground_truth["position"] == [1]


def test_auair_cannot_accept_invented_pose(tmp_path):
    sample = _sample(tmp_path, 1, position=False, orientation=True)

    with pytest.raises(ValueError, match="AU-AIR pose ground truth"):
        create_evaluation_manifest(
            dataset="auair",
            dataset_sequence_path=tmp_path,
            samples=[sample],
            frame_selection_policy={"policy": "filename_sorted_sequence_index"},
        )


def test_requested_frame_ids_produce_identical_lists_across_model_selections(tmp_path):
    loader = SyntheticLoader([_sample(tmp_path, 3), _sample(tmp_path, 1), _sample(tmp_path, 2)])

    first = select_evaluation_samples(loader, requested_frame_ids=[1, 2, 3])
    second = select_evaluation_samples(loader, requested_frame_ids=[1, 2, 3])

    assert [sample.frame_id for sample in first] == [1, 2, 3]
    assert [sample.frame_id for sample in second] == [1, 2, 3]


def test_shared_manifest_rejects_duplicate_reordered_or_missing_samples(tmp_path):
    first = _sample(tmp_path, 3, timestamp=3.0)
    second = _sample(tmp_path, 1, timestamp=1.0)
    manifest = create_evaluation_manifest(
        dataset="zurich_mav",
        dataset_sequence_path=tmp_path,
        samples=[first, second],
        frame_selection_policy={"policy": "ordered_input"},
    )

    validate_evaluation_manifest_samples(
        manifest,
        dataset="zurich_mav",
        sequence_path=tmp_path,
        samples=[first, second],
    )

    with pytest.raises(ValueError, match="duplicate frame IDs"):
        validate_evaluation_manifest_samples(
            manifest,
            dataset="zurich_mav",
            sequence_path=tmp_path,
            samples=[first, first],
        )

    with pytest.raises(ValueError, match="order differs"):
        validate_evaluation_manifest_samples(
            manifest,
            dataset="zurich_mav",
            sequence_path=tmp_path,
            samples=[second, first],
        )

    with pytest.raises(ValueError, match="IDs differ"):
        validate_evaluation_manifest_samples(
            manifest,
            dataset="zurich_mav",
            sequence_path=tmp_path,
            samples=[first],
        )


def test_shared_manifest_rejects_dataset_and_sequence_mismatch(tmp_path):
    sample = _sample(tmp_path, 1)
    manifest = create_evaluation_manifest(
        dataset="zurich_mav",
        dataset_sequence_path=tmp_path,
        samples=[sample],
        frame_selection_policy={"policy": "ordered_input"},
    )

    with pytest.raises(ValueError, match="dataset"):
        validate_evaluation_manifest_samples(
            manifest,
            dataset="auair",
            sequence_path=tmp_path,
            samples=[sample],
        )

    with pytest.raises(ValueError, match="sequence"):
        validate_evaluation_manifest_samples(
            manifest,
            dataset="zurich_mav",
            sequence_path=tmp_path / "other",
            samples=[sample],
        )


def test_invalid_and_corrupt_evaluation_manifests_are_rejected(tmp_path):
    manifest_path = tmp_path / "evaluation.json"
    manifest_path.write_text('{"selected_frame_ids": [1, 1]}', encoding="utf-8")

    with pytest.raises(ValueError):
        EvaluationManifest.load(manifest_path)


def test_legacy_experiment_manifest_without_evaluation_reference_loads(tmp_path):
    manifest_path = tmp_path / "experiment.json"
    manifest_path.write_text(
        '{"schema_version":"1.0","run_id":"legacy","dataset":"zurich_mav","model":"vggt"}',
        encoding="utf-8",
    )

    manifest = ExperimentManifest.load(manifest_path)
    assert manifest.run_id == "legacy"
    assert manifest.evaluation_manifest_id is None
    assert manifest.evaluation_manifest_path is None
