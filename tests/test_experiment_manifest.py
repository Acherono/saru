from pathlib import Path

import numpy as np
import pytest

from scripts.experiment_manifest import (
    SCHEMA_VERSION,
    ExperimentManifest,
    build_model_configuration,
    create_experiment_manifest,
    create_unique_output_directory,
    generate_run_id,
)


def test_manifest_creation_has_schema_and_available_fields(tmp_path):
    run_dir, run_id = create_unique_output_directory(tmp_path, "zurich_mav", "vggt")
    manifest = create_experiment_manifest(
        run_id=run_id,
        dataset="zurich_mav",
        sequence="data/zurich_mav",
        model="vggt",
        checkpoint="facebook/VGGT-1B",
        data_root=tmp_path / "data" / "zurich_mav",
        frame_ids=[1, 2, 3],
        frame_count=3,
        frame_selection={"max_frames": 3, "target_size": [384, 288]},
        ground_truth={
            "position_available": True,
            "orientation_available": False,
            "position_frame_ids": [1, 2, 3],
            "orientation_frame_ids": [],
        },
        image_dimensions=[[288, 384]],
        model_configuration=build_model_configuration("vggt"),
        execution_environment={"device": "cpu", "precision": "float32"},
        evaluation_configuration={
            "enabled_metrics": ["ATE", "pairwise_scale", "RPE"],
            "alignment_method": "Umeyama",
        },
    )

    assert manifest.schema_version == SCHEMA_VERSION
    assert manifest.run_id == run_id
    assert manifest.created_at.endswith("Z")
    assert manifest.status == "INITIALIZED"
    assert manifest.input_data["selected_frame_ids"] == [1, 2, 3]
    assert manifest.results["output_directory"] is None


def test_unique_run_ids_are_distinct():
    first = generate_run_id()
    second = generate_run_id()

    assert first != second
    assert len(first) >= 20


def test_manifest_json_round_trip(tmp_path):
    run_dir, run_id = create_unique_output_directory(tmp_path, "auair", "dust3r")
    manifest = create_experiment_manifest(
        run_id=run_id,
        dataset="auair",
        sequence="data/auair",
        model="dust3r",
        checkpoint=None,
        data_root=tmp_path / "data" / "auair",
        frame_ids=[0, 1],
        frame_count=2,
        frame_selection={"max_frames": 2, "target_size": None},
        ground_truth={
            "position_available": False,
            "orientation_available": False,
            "position_frame_ids": [],
            "orientation_frame_ids": [],
        },
        image_dimensions=[],
        model_configuration=build_model_configuration("dust3r"),
        execution_environment={"device": "cpu", "precision": "float32"},
        evaluation_configuration={"enabled_metrics": []},
    )
    manifest.update_status("PARTIAL", error="No verified pose ground truth", output_directory=run_dir)
    manifest_path = manifest.save(run_dir / "experiment_manifest.json")

    loaded = ExperimentManifest.load(manifest_path)

    assert loaded.to_dict() == manifest.to_dict()
    assert loaded.status == "PARTIAL"
    assert loaded.error == "No verified pose ground truth"


def test_missing_optional_manifest_metadata_loads_safely():
    loaded = ExperimentManifest.from_dict({
        "schema_version": "1.0",
        "run_id": "legacy",
        "dataset": "zurich_mav",
        "model": "vggt",
    })

    assert loaded.status == "UNKNOWN"
    assert loaded.checkpoint is None
    assert loaded.input_data == {}
    assert loaded.results == {}


@pytest.mark.parametrize(
    ("model", "expected_key", "expected_value"),
    [
        ("dust3r", "iterations", 300),
        ("mast3r", "iterations", 200),
        ("vggt", "checkpoint", "facebook/VGGT-1B"),
        ("vggt_omega", "checkpoint", "checkpoints/vggt-omega/vggt_omega_1b_512.pt"),
    ],
)
def test_model_specific_manifest_configuration(model, expected_key, expected_value):
    config = build_model_configuration(model)
    assert config[expected_key] == expected_value


def test_failed_and_incomplete_manifest_statuses(tmp_path):
    run_dir, run_id = create_unique_output_directory(tmp_path, "zurich_mav", "mast3r")
    manifest = create_experiment_manifest(
        run_id=run_id,
        dataset="zurich_mav",
        sequence=None,
        model="mast3r",
        checkpoint=None,
        data_root=tmp_path,
        frame_ids=[],
        frame_count=0,
        frame_selection={"max_frames": 5, "target_size": None},
        ground_truth={"position_available": False, "orientation_available": False},
        image_dimensions=[],
        model_configuration=build_model_configuration("mast3r"),
        execution_environment={"device": "cpu"},
        evaluation_configuration={"enabled_metrics": ["ATE"]},
    )

    manifest.update_status("RUNNING", output_directory=run_dir)
    assert manifest.status == "RUNNING"

    manifest.update_status("ERROR", error="checkpoint unavailable", output_directory=run_dir)
    manifest.save(run_dir / "experiment_manifest.json")

    loaded = ExperimentManifest.load(run_dir / "experiment_manifest.json")
    assert loaded.status == "ERROR"
    assert loaded.error == "checkpoint unavailable"


def test_failed_benchmark_creates_error_manifest(tmp_path):
    import scripts.benchmark as benchmark_module

    class FailingDummyRunner:
        method_name = "failing_dummy"

        def __init__(self, device=None):
            raise RuntimeError("synthetic runner failure")

    benchmark_module.RUNNER_REGISTRY["failing_dummy"] = FailingDummyRunner
    try:
        record = benchmark_module.run_single_benchmark(
            dataset_name="zurich_mav",
            runner_name="failing_dummy",
            data_dir=benchmark_module.Path("data/zurich_mav"),
            out_dir=tmp_path / "runs",
            max_frames=1,
            target_size=(64, 64),
            device="cpu",
        )
    finally:
        benchmark_module.RUNNER_REGISTRY.pop("failing_dummy", None)

    manifest = ExperimentManifest.load(record["manifest_path"])
    assert record["status"] == "ERROR"
    assert manifest.status == "ERROR"
    assert "synthetic runner failure" in (manifest.error or "")


def test_output_collision_protection(tmp_path):
    first_dir, run_id = create_unique_output_directory(tmp_path, "zurich_mav", "vggt", run_id="fixed-run")
    assert first_dir.is_dir()

    with pytest.raises(FileExistsError, match="already exists"):
        create_unique_output_directory(tmp_path, "zurich_mav", "vggt", run_id="fixed-run")


def test_unique_output_directory_does_not_reuse_existing_run(tmp_path):
    first_dir, first_id = create_unique_output_directory(tmp_path, "auair", "dust3r")
    second_dir, second_id = create_unique_output_directory(tmp_path, "auair", "dust3r")

    assert first_dir != second_dir
    assert first_id != second_id


def test_legacy_result_npz_remains_readable(tmp_path):
    legacy_path = tmp_path / "legacy_result.npz"
    np.savez_compressed(
        legacy_path,
        frame_ids=np.asarray([1, 2]),
        camera_poses=np.stack([np.eye(4), np.eye(4)]),
        point_cloud=np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
        confidence=np.asarray([1.0, 2.0]),
    )

    with np.load(legacy_path) as data:
        assert "point_frame_ids" not in data.files
        assert data["frame_ids"].tolist() == [1, 2]
        assert data["point_cloud"].shape == (2, 3)
