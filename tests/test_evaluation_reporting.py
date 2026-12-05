import json

import numpy as np
import pytest

from scripts.evaluation_reporting import (
    MetricValidity,
    compute_point_cloud_statistics,
    generate_scientific_markdown_table,
    metric_available,
    metric_invalid,
    metric_not_applicable,
    metric_set_from_json,
    metric_set_to_dict,
    metric_unavailable,
)


def test_two_pose_rpe_transition_uses_one_valid_sample():
    metric = metric_available("RPE_translation", 0.5, "m", 1, 1)
    assert metric.status == "AVAILABLE"
    assert metric.valid_samples == 1


def test_markdown_includes_zurich_sparse_and_position_metric_metadata():
    record = {
        "run_id": "run-1",
        "evaluation_manifest_id": "eval-1",
        "dataset": "zurich_mav",
        "model": "test-model",
        "status": "PARTIAL",
        "metric_validity": {},
        "sparse_position_coverage": {
            "position_available": 12,
            "position_missing": 338,
            "total_frames": 350,
        },
        "position_metrics": {
            "sim3_aligned_position_ate": {
                "metric_name": "Sim(3)-aligned position ATE",
                "availability_status": "AVAILABLE",
                "alignment_method": "Umeyama Sim(3)",
                "matched_position_count": 12,
                "scale_direction": "ground_truth ~= scale * prediction",
                "invalid_reason": None,
                "scientific_limitations": ["Position-only metric; not a full 6-DoF pose ATE."],
            }
        },
    }

    markdown = generate_scientific_markdown_table([record])

    assert "Sparse position coverage: 12/350" in markdown
    assert "Missing position GT: 338/350" in markdown
    assert "Orientation GT unavailable" in markdown
    assert "Position-only metric scope" in markdown
    assert "Umeyama Sim(3)" in markdown
    assert "Scale direction: ground_truth ~= scale * prediction" in markdown


def test_available_metric_validity():
    metric = metric_available("ATE", 0.25, "m", 5, 3)
    assert metric.status == "AVAILABLE"
    assert metric.value == 0.25
    assert metric.valid_samples == 5


def test_unavailable_missing_ground_truth_metric_validity():
    metric = metric_unavailable(
        "RPE_rotation",
        "Zurich MAV ground-truth orientation is unresolved.",
        unit="deg",
        required_minimum_samples=2,
    )
    assert metric.status == "UNAVAILABLE"
    assert metric.value is None
    assert "orientation" in metric.reason


def test_invalid_insufficient_sample_metric_validity():
    metric = metric_invalid(
        "ATE",
        "Requires at least 3 valid samples.",
        unit="m",
        valid_samples=2,
        required_minimum_samples=3,
    )
    assert metric.status == "INVALID"
    assert metric.valid_samples == 2


def test_not_applicable_auair_pose_metric():
    metric = metric_not_applicable(
        "RPE_translation",
        "AU-AIR has no verified pose ground truth.",
        unit="m",
        required_minimum_samples=2,
    )
    assert metric.status == "NOT_APPLICABLE"


def test_metric_validity_json_round_trip():
    original = metric_available("pairwise_scale", 2.0, "dimensionless", 4, 2)
    payload = original.to_dict()
    loaded = MetricValidity.from_dict(payload)

    assert loaded.to_dict() == payload


def test_metric_set_json_round_trip():
    original = {
        "ATE": metric_available("ATE", 0.5, "m", 4, 3),
        "RPE_rotation": metric_unavailable("RPE_rotation", "Orientation GT unavailable.", unit="deg", required_minimum_samples=2),
    }
    payload = metric_set_to_dict(original)
    loaded = metric_set_from_json(payload)

    assert loaded["ATE"].status == "AVAILABLE"
    assert loaded["RPE_rotation"].status == "UNAVAILABLE"


def test_point_cloud_statistics_all_fields():
    points = np.asarray([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [np.nan, 0.0, 0.0],
    ])
    confidence = np.asarray([1.0, 2.0, 3.0, 4.0])
    frame_ids = np.asarray([3, 3, 8, 8], dtype=np.int64)

    stats = compute_point_cloud_statistics(
        points,
        confidence,
        frame_ids,
        retained_point_count=3,
        sor_configuration={"applied": True, "k": 2, "std_ratio": 1.5},
    )

    assert stats["original_point_count"] == 4
    assert stats["finite_point_count"] == 3
    assert stats["retained_point_count"] == 3
    assert stats["confidence_count"] == 4
    assert stats["confidence"]["minimum"] == 1.0
    assert stats["confidence"]["maximum"] == 4.0
    assert stats["confidence"]["mean"] == 2.5
    assert stats["points_per_frame"] == {"3": 2, "8": 2}
    assert stats["sor_configuration"]["applied"] is True
    assert stats["retained_point_ratio"] == 0.75


def test_point_cloud_without_optional_metadata():
    stats = compute_point_cloud_statistics(np.asarray([[0.0, 0.0, 0.0]]))

    assert stats["confidence"] is None
    assert stats["confidence_count"] == 0
    assert stats["points_per_frame"] == {}


def test_point_cloud_malformed_shape_is_rejected():
    with pytest.raises(ValueError, match="shape"):
        compute_point_cloud_statistics(np.asarray([[0.0, 1.0], [2.0, 3.0]]))


def test_confidence_mismatch_is_rejected():
    with pytest.raises(ValueError, match="must match point count"):
        compute_point_cloud_statistics(
            np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
            np.asarray([1.0]),
        )


def test_malformed_point_frame_ids_are_rejected():
    with pytest.raises(ValueError, match="must match point count"):
        compute_point_cloud_statistics(
            np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
            point_frame_ids=np.asarray([3], dtype=np.int64),
        )


def test_markdown_displays_metric_reasons_not_values():
    record = {
        "run_id": "run-1",
        "evaluation_manifest_id": "eval-1",
        "dataset": "zurich_mav",
        "model": "vggt",
        "status": "PARTIAL",
        "metric_validity": {
            "ATE": metric_available("ATE", 0.25, "m", 5, 3).to_dict(),
            "RPE_translation": metric_unavailable(
                "RPE_translation",
                "Zurich MAV ground-truth orientation is unresolved.",
                unit="m",
            ).to_dict(),
            "RPE_rotation": metric_unavailable(
                "RPE_rotation",
                "Zurich MAV ground-truth orientation is unresolved.",
                unit="deg",
            ).to_dict(),
        },
        "point_cloud_statistics": {
            "finite_point_count": 100,
            "original_point_count": 120,
        },
    }

    markdown = generate_scientific_markdown_table([record])

    assert "0.25 m" in markdown
    assert "UNAVAILABLE: Zurich MAV ground-truth orientation is unresolved." in markdown
    assert "run-1" in markdown
    assert "eval-1" in markdown


def test_legacy_record_without_metric_validity_remains_readable():
    record = {
        "run_id": "legacy",
        "dataset": "zurich_mav",
        "model": "mast3r",
        "status": "PARTIAL",
        "ate_rmse": 0.1,
        "rpe_status": "UNAVAILABLE",
    }

    markdown = generate_scientific_markdown_table([record])

    assert "UNAVAILABLE: No metric validity metadata" in markdown
