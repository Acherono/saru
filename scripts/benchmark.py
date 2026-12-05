"""
Automatisierte Orchestrierung und Benchmark-Auswertung fuer 3D-Rekonstruktionsmodelle.

Lauft alle ausgewaehlten Datensaetze und Modell-Runner durch, berechnet Laufzeiten 
sowie ATE/RPE-Metriken und speichert die Ergebnisse als Markdown-Tabelle und JSON.
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Type

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dataset_loader import ZurichMAVLoader, AUAIRLoader, FrameSample, BaseDatasetLoader
from inference import (
    BaseRunner,
    VGGTOmegaRunner,
    DUSt3RRunner,
    MASt3RRunner,
    VGGTRunner,
    ReconstructionResult,
)
from metrics import compute_ate, compute_pairwise_scale, compute_rpe
from evaluation_reporting import (
    compute_point_cloud_statistics,
    generate_scientific_markdown_table,
    metric_available,
    metric_invalid,
    metric_not_applicable,
    metric_unavailable,
    metric_set_to_dict,
)
from experiment_manifest import (
    build_execution_environment,
    build_model_configuration,
    create_experiment_manifest,
    create_unique_output_directory,
)
from evaluation_manifest import (
    create_evaluation_manifest,
    select_evaluation_samples,
    validate_evaluation_manifest_samples,
)


# Registrierung verfuegbarer Datensatz-Loader
LOADER_REGISTRY: Dict[str, Type[BaseDatasetLoader]] = {
    "zurich_mav": ZurichMAVLoader,
    "auair": AUAIRLoader,
}

# Registrierung verfuegbarer Modell-Runner
RUNNER_REGISTRY: Dict[str, Type[BaseRunner]] = {
    "vggt_omega": VGGTOmegaRunner,
    "vggt": VGGTRunner,
    "dust3r": DUSt3RRunner,
    "mast3r": MASt3RRunner,
}


def _finalize_benchmark_manifest(
    manifest,
    manifest_path: Path,
    run_dir: Path,
    record: Dict[str, Any],
) -> None:
    status = str(record.get("status", "ERROR"))
    error = record.get("error_msg")
    artifact_paths = [
        str(manifest_path),
        str(run_dir / f"{record['model']}_result.npz"),
        str(run_dir / f"{record['model']}_meta.json"),
    ]
    evaluation_manifest_path = record.get("evaluation_manifest_path")
    if evaluation_manifest_path:
        artifact_paths.append(str(evaluation_manifest_path))
    manifest.update_status(
        status,
        error=(str(error) if error is not None else None),
        output_directory=run_dir,
        result_artifacts=[path for path in artifact_paths if Path(path).exists()],
    )
    manifest.save(manifest_path)


def run_single_benchmark(
    dataset_name: str,
    runner_name: str,
    data_dir: Path,
    out_dir: Path,
    max_frames: Optional[int] = None,
    target_size: Optional[tuple[int, int]] = (384, 288),
    device: Optional[str] = None,
    samples: Optional[List[FrameSample]] = None,
    evaluation_manifest: Optional[Any] = None,
    evaluation_manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Fuehrt ein einzelnes Modell auf einem bestimmten Datensatz aus und berechnet Metriken.
    """
    print(f"\n==================================================")
    print(f" Starte Benchmark: Datensatz='{dataset_name}' | Modell='{runner_name}'")
    print(f"==================================================")

    run_dir, run_id = create_unique_output_directory(out_dir, dataset_name, runner_name)
    manifest_path = run_dir / "experiment_manifest.json"

    model_configuration = build_model_configuration(runner_name)
    checkpoint_identifier = model_configuration.get("checkpoint")
    manifest = create_experiment_manifest(
        run_id=run_id,
        dataset=dataset_name,
        sequence=str(data_dir),
        model=runner_name,
        checkpoint=(str(checkpoint_identifier) if checkpoint_identifier is not None else None),
        data_root=Path(data_dir),
        frame_ids=[],
        frame_count=0,
        frame_selection={"max_frames": max_frames, "target_size": target_size},
        ground_truth={
            "position_available": False,
            "orientation_available": False,
            "position_frame_ids": [],
            "orientation_frame_ids": [],
        },
        image_dimensions=[],
        model_configuration=model_configuration,
        execution_environment=build_execution_environment(device),
        evaluation_configuration={
            "enabled_metrics": ["ATE", "pairwise_scale", "RPE"],
            "alignment_method": "Umeyama",
            "scale_handling": "Sim(3) for ATE; position-distance scale for pairwise_scale",
            "rpe_delta": 1,
            "rpe_orientation_gate": True,
            "postprocessing": {"clean_point_cloud": False, "sor": None},
        },
        evaluation_manifest_id=(
            evaluation_manifest.evaluation_manifest_id
            if evaluation_manifest is not None
            else None
        ),
        evaluation_manifest_path=evaluation_manifest_path,
    )
    manifest.results["output_directory"] = str(run_dir)
    manifest.save(manifest_path)

    record: Dict[str, Any] = {
        "dataset": dataset_name,
        "model": runner_name,
        "num_frames": 0,
        "inference_time_s": 0.0,
        "status": "PARTIAL",
        "error_msg": None,
        "ate_rmse": None,
        "ate_mean": None,
        "ate_valid": False,
        "sim3_scale": None,
        "pairwise_scale": None,
        "pairwise_valid": False,
        "rpe_status": "UNAVAILABLE",
        "rpe_valid": False,
        "rpe_trans_rmse": None,
        "rpe_rot_rmse_deg": None,
        "matched_frame_ids": [],
        "num_matched_frames": 0,
        "num_prediction_frames": 0,
        "num_ground_truth_frames": 0,
        "num_ground_truth_orientation_frames": 0,
        "ground_truth_position_valid": False,
        "ground_truth_orientation_valid": False,
        "ground_truth_orientation_status": "UNAVAILABLE",
        "run_id": run_id,
        "output_dir": str(run_dir),
        "manifest_path": str(manifest_path),
        "evaluation_manifest_id": None,
        "evaluation_manifest_path": None,
        "sample_counts": {
            "requested_frame_count": max_frames if max_frames is not None else None,
            "selected_frame_count": 0,
            "successfully_reconstructed_frame_count": 0,
            "matched_prediction_ground_truth_frame_count": 0,
            "valid_position_ground_truth_count": 0,
            "valid_orientation_ground_truth_count": 0,
            "failed_frame_count": 0,
            "skipped_frame_count": 0,
        },
        "metric_validity": {},
        "position_metrics": {},
        "sparse_position_coverage": None,
        "point_cloud_statistics": None,
        "filtering_information": {
            "confidence_filter_applied": False,
            "sor_applied": False,
            "sor_configuration": None,
        },
    }

    # 1. Datensatz laden
    if dataset_name not in LOADER_REGISTRY:
        record["status"] = "ERROR"
        record["error_msg"] = f"Unbekannter Datensatz: {dataset_name}"
        manifest.update_status("ERROR", error=record["error_msg"], output_directory=run_dir)
        manifest.save(manifest_path)
        return record

    try:
        if samples is None:
            loader = LOADER_REGISTRY[dataset_name](data_dir=data_dir)
            samples = select_evaluation_samples(
                loader,
                max_frames=max_frames,
                target_size=target_size,
            )

        if evaluation_manifest is not None:
            validate_evaluation_manifest_samples(
                evaluation_manifest,
                dataset=dataset_name,
                sequence_path=data_dir,
                samples=samples,
            )

        if evaluation_manifest is None:
            evaluation_manifest = create_evaluation_manifest(
                dataset=dataset_name,
                dataset_sequence_path=data_dir,
                samples=samples,
                frame_selection_policy={
                    "policy": "first_sorted_unique_frames",
                    "max_frames": max_frames,
                    "target_size": target_size,
                    "requested_frame_ids": None,
                },
            )
            evaluation_manifest_path = run_dir / "evaluation_manifest.json"
            evaluation_manifest.save(evaluation_manifest_path)
            manifest.evaluation_manifest_id = evaluation_manifest.evaluation_manifest_id
            manifest.evaluation_manifest_path = str(evaluation_manifest_path)
            record["evaluation_manifest_id"] = evaluation_manifest.evaluation_manifest_id
            record["evaluation_manifest_path"] = str(evaluation_manifest_path)
        record["num_frames"] = len(samples)
        record["sample_counts"]["selected_frame_count"] = len(samples)
        frame_ids = [sample.frame_id for sample in samples]
        image_dimensions = [
            [height, width]
            for height, width in sorted({
                (int(sample.image.shape[0]), int(sample.image.shape[1]))
                for sample in samples
                if sample.image is not None
            })
        ]
        position_ids = [
            sample.frame_id
            for sample in samples
            if sample.position_gt_valid and sample.position_gt is not None
        ]
        orientation_ids = [
            sample.frame_id
            for sample in samples
            if sample.orientation_gt_valid and sample.pose_gt is not None
        ]
        manifest.evaluation_manifest_id = evaluation_manifest.evaluation_manifest_id
        manifest.evaluation_manifest_path = (
            str(evaluation_manifest_path)
            if evaluation_manifest_path is not None
            else None
        )
        manifest.input_data["selected_frame_ids"] = frame_ids
        manifest.input_data["frame_count"] = len(samples)
        manifest.input_data["image_dimensions"] = image_dimensions
        manifest.input_data["ground_truth_availability"] = {
            "position_available": bool(position_ids),
            "orientation_available": bool(orientation_ids),
            "position_frame_ids": position_ids,
            "orientation_frame_ids": orientation_ids,
            "evaluation_manifest_id": evaluation_manifest.evaluation_manifest_id,
            "evaluation_manifest_path": (
                str(evaluation_manifest_path)
                if evaluation_manifest_path is not None
                else None
            ),
        }
        if evaluation_manifest is not None:
            record["evaluation_manifest_id"] = evaluation_manifest.evaluation_manifest_id
            record["evaluation_manifest_path"] = (
                str(evaluation_manifest_path)
                if evaluation_manifest_path is not None
                else None
            )
        manifest.status = "RUNNING"
        manifest.results["completion_status"] = "RUNNING"
        manifest.save(manifest_path)
        if not samples:
            record["status"] = "SKIPPED"
            record["sample_counts"]["skipped_frame_count"] = record["num_frames"]
            record["error_msg"] = f"Keine Bilder im Ordner {data_dir} gefunden."
            manifest.update_status("SKIPPED", error=record["error_msg"], output_directory=run_dir)
            manifest.save(manifest_path)
            return record
    except Exception as e:
        record["status"] = "ERROR"
        record["error_msg"] = f"Fehler beim Laden der Daten: {str(e)}"
        manifest.update_status("ERROR", error=record["error_msg"], output_directory=run_dir)
        manifest.save(manifest_path)
        return record

    # 2. Modell initialisieren & Inferenz ausfuehren
    if runner_name not in RUNNER_REGISTRY:
        record["status"] = "ERROR"
        record["error_msg"] = f"Unbekanntes Modell: {runner_name}"
        manifest.update_status("ERROR", error=record["error_msg"], output_directory=run_dir)
        manifest.save(manifest_path)
        return record

    try:
        runner = RUNNER_REGISTRY[runner_name](device=device)
        result: ReconstructionResult = runner.run(samples)
        record["inference_time_s"] = round(result.inference_time_s, 3)

        selected_ids = [int(sample.frame_id) for sample in samples]
        predicted_ids = [int(frame_id) for frame_id in result.frame_ids]
        missing_prediction_ids = [frame_id for frame_id in selected_ids if frame_id not in predicted_ids]
        unexpected_prediction_ids = [frame_id for frame_id in predicted_ids if frame_id not in selected_ids]
        if missing_prediction_ids or unexpected_prediction_ids or predicted_ids != selected_ids:
            record["sample_counts"]["successfully_reconstructed_frame_count"] = len(set(predicted_ids) & set(selected_ids))
            record["sample_counts"]["failed_frame_count"] = len(missing_prediction_ids)
            raise ValueError(
                f"Prediction frame IDs do not match canonical selected frame IDs: "
                f"missing={missing_prediction_ids}, unexpected={unexpected_prediction_ids}, "
                f"predicted={predicted_ids}, canonical={selected_ids}."
            )

        gt_position_by_id = {
            sample.frame_id: (
                np.asarray(sample.position_gt, dtype=np.float64)
                if sample.position_gt_valid and sample.position_gt is not None
                else (
                    np.asarray(sample.pose_gt, dtype=np.float64)[:3, 3]
                    if sample.pose_gt is not None
                    else None
                )
            )
            for sample in samples
        }
        gt_position_by_id = {
            frame_id: position
            for frame_id, position in gt_position_by_id.items()
            if position is not None
        }
        gt_orientation_by_id = {
            sample.frame_id: sample.pose_gt
            for sample in samples
            if sample.orientation_gt_valid and sample.pose_gt is not None
        }
        record["num_ground_truth_frames"] = len(gt_position_by_id)
        record["num_ground_truth_orientation_frames"] = len(gt_orientation_by_id)
        record["ground_truth_position_valid"] = bool(gt_position_by_id)
        record["ground_truth_orientation_valid"] = bool(gt_orientation_by_id)
        record["sample_counts"]["valid_position_ground_truth_count"] = len(gt_position_by_id)
        if dataset_name == "zurich_mav":
            record["sparse_position_coverage"] = {
                "position_available": len(gt_position_by_id),
                "position_missing": max(0, len(samples) - len(gt_position_by_id)),
                "total_frames": len(samples),
                "orientation_gt_status": "UNAVAILABLE",
                "metric_scope": "POSITION_ONLY",
                "scientific_limitations": [
                    "Exact camera reference point is unverified.",
                    "UTM vertical datum is unverified.",
                    "Raw Euler fields are not converted to rotations.",
                ],
            }
        record["sample_counts"]["valid_orientation_ground_truth_count"] = len(gt_orientation_by_id)
        manifest.input_data["ground_truth_availability"] = {
            "position_available": bool(gt_position_by_id),
            "orientation_available": bool(gt_orientation_by_id),
            "position_frame_ids": sorted(gt_position_by_id),
            "orientation_frame_ids": sorted(gt_orientation_by_id),
        }

        if dataset_name == "zurich_mav":
            orientation_source = "omega/phi/kappa fields exist but Euler convention is unresolved"
            record["ground_truth_orientation_status"] = "UNAVAILABLE"
        elif gt_orientation_by_id:
            orientation_source = "verified full ground-truth pose matrices provided by dataset loader"
            record["ground_truth_orientation_status"] = "VALID"
        else:
            orientation_source = "no verified orientation ground truth provided by dataset loader"
            record["ground_truth_orientation_status"] = "UNAVAILABLE"

        ground_truth_metadata = {
            "ground_truth_position_valid": bool(gt_position_by_id),
            "ground_truth_position_frame_ids": sorted(gt_position_by_id),
            "ground_truth_orientation_valid": bool(gt_orientation_by_id),
            "ground_truth_orientation_status": record["ground_truth_orientation_status"],
            "ground_truth_orientation_source": orientation_source,
            "ground_truth_orientation_raw_by_frame_id": {
                str(sample.frame_id): sample.orientation_gt_raw
                for sample in samples
                if sample.orientation_gt_raw is not None
            },
        }

        # Inferenz-Ergebnis (.npz & .json) speichern
        save_path = run_dir
        result.save(save_path, metadata=ground_truth_metadata)
        record["sample_counts"]["successfully_reconstructed_frame_count"] = (
            len(result.frame_ids) if result.camera_poses is not None else 0
        )
        try:
            sor_configuration = {
                "applied": False,
                "k": None,
                "std_ratio": None,
            }
            record["point_cloud_statistics"] = compute_point_cloud_statistics(
                result.point_cloud,
                result.confidence,
                result.point_frame_ids,
                sor_configuration=sor_configuration,
            )
        except ValueError as point_stats_error:
            record["status"] = "ERROR"
            record["error_msg"] = f"Point-cloud statistics invalid: {point_stats_error}"
            manifest.update_status("ERROR", error=record["error_msg"], output_directory=run_dir)
            manifest.save(manifest_path)
            return record
        manifest.execution_environment["device"] = result.device
        manifest.execution_environment["precision"] = (
            "float32" if result.device == "cpu" else None
        )
        manifest.update_status(
            "RUNNING",
            output_directory=run_dir,
            result_artifacts=[
                str(run_dir / f"{result.method}_result.npz"),
                str(run_dir / f"{result.method}_meta.json"),
                str(manifest_path),
            ],
        )
        manifest.save(manifest_path)
    except Exception as e:
        print(f"[Benchmark] Fehler bei Ausfuehrung von {runner_name}: {e}")
        record["status"] = "ERROR"
        record["sample_counts"]["failed_frame_count"] = len(samples)
        record["error_msg"] = str(e)
        record["metric_validity"] = metric_set_to_dict({
            "ATE": metric_unavailable("ATE", "Inference failed; metrics could not be evaluated.", unit="m", valid_samples=0, required_minimum_samples=3),
            "pairwise_scale": metric_unavailable("pairwise_scale", "Inference failed; metrics could not be evaluated.", unit="dimensionless", valid_samples=0, required_minimum_samples=2),
            "RPE_translation": metric_unavailable("RPE_translation", "Inference failed; metrics could not be evaluated.", unit="m", valid_samples=0, required_minimum_samples=1),
            "RPE_rotation": metric_unavailable("RPE_rotation", "Inference failed; metrics could not be evaluated.", unit="deg", valid_samples=0, required_minimum_samples=1),
        })
        manifest.update_status("ERROR", error=record["error_msg"], output_directory=run_dir)
        manifest.save(manifest_path)
        return record

    # 3. Metriken berechnen (position GT is independent of orientation GT).
    pred_pose_by_id = {
        int(frame_id): pose
        for frame_id, pose in zip(result.frame_ids, result.camera_poses)
    } if result.camera_poses is not None else {}
    common_ids = [
        frame_id
        for frame_id in [int(sample.frame_id) for sample in samples]
        if frame_id in gt_position_by_id and frame_id in pred_pose_by_id
    ]
    record["num_prediction_frames"] = len(pred_pose_by_id)
    record["matched_frame_ids"] = common_ids
    record["num_matched_frames"] = len(common_ids)
    record["sample_counts"]["matched_prediction_ground_truth_frame_count"] = len(common_ids)

    if common_ids:
        try:
            gt_positions = np.stack([gt_position_by_id[frame_id] for frame_id in common_ids], axis=0)
            pred_positions = np.stack([pred_pose_by_id[frame_id][:3, 3] for frame_id in common_ids], axis=0)

            direct = compute_ate(gt_positions, pred_positions, align=False, frame_ids=common_ids)
            rigid = compute_ate(gt_positions, pred_positions, align=True, with_scale=False, frame_ids=common_ids)
            ate = compute_ate(gt_positions, pred_positions, align=True, with_scale=True, frame_ids=common_ids)
            pairwise = compute_pairwise_scale(gt_positions, pred_positions, frame_ids=common_ids)
            record["position_metrics"] = {
                "direct_position_error": direct,
                "rigidly_aligned_position_ate": rigid,
                "sim3_aligned_position_ate": ate,
                "pairwise_scale_diagnostic": pairwise,
            }

            record["ate_valid"] = bool(ate["ate_valid"])
            record["ate_rmse"] = round(ate["ate_rmse"], 4) if ate["ate_valid"] else None
            record["ate_mean"] = round(ate["ate_mean"], 4) if ate["ate_valid"] else None
            record["sim3_scale"] = ate["sim3_scale"] if ate["ate_valid"] else None
            record["pairwise_valid"] = bool(pairwise["pairwise_valid"])
            record["pairwise_scale"] = pairwise["pairwise_scale"] if pairwise["pairwise_valid"] else None

            if ate["ate_valid"]:
                ate_validity = metric_available(
                    "ATE",
                    float(ate["ate_rmse"]),
                    "m",
                    len(common_ids),
                    3,
                )
            elif len(common_ids) < 3:
                ate_validity = metric_invalid(
                    "ATE",
                    f"Insufficient valid samples: requires at least 3, received {len(common_ids)}.",
                    unit="m",
                    valid_samples=len(common_ids),
                    required_minimum_samples=3,
                )
            else:
                ate_validity = metric_invalid(
                    "ATE",
                    "Matched positions contain invalid or non-finite values.",
                    unit="m",
                    valid_samples=len(common_ids),
                    required_minimum_samples=3,
                )

            if pairwise["pairwise_valid"]:
                pairwise_validity = metric_available(
                    "pairwise_scale",
                    float(pairwise["pairwise_scale"]),
                    "dimensionless",
                    len(common_ids),
                    2,
                )
            else:
                pairwise_validity = metric_invalid(
                    "pairwise_scale",
                    f"Requires at least 2 valid position samples; received {len(common_ids)}.",
                    unit="dimensionless",
                    valid_samples=len(common_ids),
                    required_minimum_samples=2,
                )

            orientation_ids = [
                frame_id
                for frame_id in common_ids
                if frame_id in gt_orientation_by_id
            ]
            rpe = None
            if orientation_ids:
                gt_pose_sub = np.stack([gt_orientation_by_id[frame_id] for frame_id in orientation_ids], axis=0)
                pred_pose_sub = np.stack([pred_pose_by_id[frame_id] for frame_id in orientation_ids], axis=0)
                rpe = compute_rpe(gt_pose_sub, pred_pose_sub, delta=1, orientation_gt_valid=True)

            if rpe is None:
                record["rpe_status"] = "UNAVAILABLE"
                record["rpe_valid"] = False
                record["rpe_trans_rmse"] = None
                record["rpe_rot_rmse_deg"] = None
                if dataset_name == "zurich_mav":
                    rpe_reason = "Zurich MAV ground-truth orientation is unresolved; verified camera poses are unavailable."
                elif dataset_name == "auair":
                    rpe_reason = "AU-AIR verified pose ground truth is unavailable."
                else:
                    rpe_reason = "Verified full-pose ground truth is unavailable."
                rpe_trans_validity = metric_unavailable(
                    "RPE_translation",
                    rpe_reason,
                    unit="m",
                    valid_samples=0,
                    required_minimum_samples=1,
                )
                rpe_rot_validity = metric_unavailable(
                    "RPE_rotation",
                    rpe_reason,
                    unit="deg",
                    valid_samples=0,
                    required_minimum_samples=1,
                )
            else:
                record["rpe_status"] = rpe["rpe_status"]
                record["rpe_valid"] = bool(rpe["rpe_valid"])
                record["rpe_trans_rmse"] = round(rpe["rpe_trans_rmse"], 4) if rpe["rpe_valid"] else None
                record["rpe_rot_rmse_deg"] = round(rpe["rpe_rot_rmse_deg"], 4) if rpe["rpe_valid"] else None
                rpe_valid_samples = max(0, len(orientation_ids) - 1)
                if rpe["rpe_valid"]:
                    rpe_trans_validity = metric_available(
                        "RPE_translation",
                        float(rpe["rpe_trans_rmse"]),
                        "m",
                        rpe_valid_samples,
                        2,
                    )
                    rpe_rot_validity = metric_available(
                        "RPE_rotation",
                        float(rpe["rpe_rot_rmse_deg"]),
                        "deg",
                        rpe_valid_samples,
                        2,
                    )
                else:
                    rpe_trans_validity = metric_invalid(
                        "RPE_translation",
                        rpe.get("rpe_status", "RPE is invalid."),
                        unit="m",
                        valid_samples=rpe_valid_samples,
                        required_minimum_samples=1,
                    )
                    rpe_rot_validity = metric_invalid(
                        "RPE_rotation",
                        rpe.get("rpe_status", "RPE is invalid."),
                        unit="deg",
                        valid_samples=rpe_valid_samples,
                        required_minimum_samples=1,
                    )

            record["metric_validity"] = metric_set_to_dict({
                "ATE": ate_validity,
                "pairwise_scale": pairwise_validity,
                "RPE_translation": rpe_trans_validity,
                "RPE_rotation": rpe_rot_validity,
            })

            if ate["ate_valid"]:
                if record["ground_truth_orientation_status"] == "VALID" and rpe and rpe["rpe_valid"]:
                    record["status"] = "SUCCESS"
                    print(f" -> Metriken fuer {len(common_ids)} gemeinsame Frame-IDs: ATE-RMSE = {record['ate_rmse']}m | RPE-Rot = {record['rpe_rot_rmse_deg']} deg")
                else:
                    record["status"] = "PARTIAL"
                    record["error_msg"] = "Position ATE and pairwise scale valid; orientation RPE unavailable."
                    print(" -> Positionsmetriken valid; Orientierung-RPE unverfuegbare GT-Orientierung.")
            else:
                record["status"] = "PARTIAL"
                record["error_msg"] = "Valid position ATE unavailable for the matched frame subset."
                print(" -> Position-ATE ist fuer die gemeinsamen Frame-IDs nicht valid.")
        except Exception as e:
            record["status"] = "ERROR"
            record["error_msg"] = f"Metrikberechnung fehlgeschlagen: {e}"
            record["metric_validity"] = metric_set_to_dict({
                "ATE": metric_invalid("ATE", record["error_msg"], unit="m", valid_samples=len(common_ids), required_minimum_samples=3),
                "pairwise_scale": metric_invalid("pairwise_scale", record["error_msg"], unit="dimensionless", valid_samples=len(common_ids), required_minimum_samples=2),
                "RPE_translation": metric_invalid("RPE_translation", record["error_msg"], unit="m", valid_samples=0, required_minimum_samples=1),
                "RPE_rotation": metric_invalid("RPE_rotation", record["error_msg"], unit="deg", valid_samples=0, required_minimum_samples=1),
            })
            print(f"[Benchmark] Warnung: Metrikberechnung fehlgeschlagen ({e})")
    else:
        if dataset_name == "zurich_mav":
            ate_reason = "No matched Zurich MAV position-GT frame IDs."
            rpe_reason = "Zurich MAV ground-truth orientation is unresolved."
        elif dataset_name == "auair":
            ate_reason = "AU-AIR verified position ground truth is unavailable."
            rpe_reason = "AU-AIR verified pose ground truth is unavailable."
        else:
            ate_reason = "No matched prediction and position-GT frame IDs."
            rpe_reason = "Verified full-pose ground truth is unavailable."
        record["metric_validity"] = metric_set_to_dict({
            "ATE": metric_unavailable("ATE", ate_reason, unit="m", valid_samples=0, required_minimum_samples=3),
            "pairwise_scale": metric_unavailable("pairwise_scale", ate_reason, unit="dimensionless", valid_samples=0, required_minimum_samples=2),
            "RPE_translation": metric_unavailable("RPE_translation", rpe_reason, unit="m", valid_samples=0, required_minimum_samples=1),
            "RPE_rotation": metric_unavailable("RPE_rotation", rpe_reason, unit="deg", valid_samples=0, required_minimum_samples=1),
        })
        record["status"] = "PARTIAL"
        record["error_msg"] = "Keine gemeinsamen Frame-IDs zwischen GT und Vorhersagen fuer Evaluation vorhanden."
        print(" -> keine gemeinsamen Frame-IDs zwischen GT und Vorhersagen fuer Evaluation vorhanden (N/A).")

    _finalize_benchmark_manifest(manifest, manifest_path, run_dir, record)
    return record


def generate_markdown_table(records: List[Dict[str, Any]]) -> str:
    """Erzeugt eine formatierte Markdown-Vergleichstabelle aus den Benchmark-Ergebnissen."""
    return generate_scientific_markdown_table(records)


def main():
    parser = argparse.ArgumentParser(description="Automatisierter Benchmark fuer 3D-Rekonstruktion.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["zurich_mav"],
        choices=list(LOADER_REGISTRY.keys()),
        help="Liste der auszufuehrenden Datensaetze.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["vggt_omega", "dust3r"],
        choices=list(RUNNER_REGISTRY.keys()),
        help="Liste der auszufuehrenden Modell-Runner.",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="data",
        help="Basisverzeichnis der Datensaetze.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="outputs/benchmark",
        help="Zielordner fuer Modellergebnisse und Benchmark-Report.",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=5,
        help="Maximale Anzahl der Frames pro Datensatz-Durchlauf (None fuer alle).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Ausfuehrungs-Device (cuda, cpu oder mps). Autodetektierung falls None.",
    )

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_dir, _ = create_unique_output_directory(out_dir, "aggregate", "benchmark")
    data_root = Path(args.data_root)

    benchmark_results: List[Dict[str, Any]] = []

    t_start = time.time()

    for ds_name in args.datasets:
        ds_path = data_root / ds_name
        loader = LOADER_REGISTRY[ds_name](data_dir=ds_path)
        samples = select_evaluation_samples(
            loader,
            max_frames=args.max_frames,
            target_size=(384, 288),
        )
        evaluation_dir = batch_dir / "evaluations" / ds_name
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        evaluation_manifest = create_evaluation_manifest(
            dataset=ds_name,
            dataset_sequence_path=ds_path,
            samples=samples,
            frame_selection_policy={
                "policy": "first_sorted_unique_frames",
                "max_frames": args.max_frames,
                "target_size": [384, 288],
                "requested_frame_ids": None,
            },
        )
        evaluation_manifest_path = evaluation_dir / "evaluation_manifest.json"
        evaluation_manifest.save(evaluation_manifest_path)

        for model_name in args.models:
            record = run_single_benchmark(
                dataset_name=ds_name,
                runner_name=model_name,
                data_dir=ds_path,
                out_dir=batch_dir,
                target_size=(384, 288),
                samples=samples,
                evaluation_manifest=evaluation_manifest,
                evaluation_manifest_path=evaluation_manifest_path,
                max_frames=args.max_frames,
                device=args.device,
            )
            benchmark_results.append(record)

    total_time = time.time() - t_start

    # Berichte erstellen und speichern
    md_table = generate_markdown_table(benchmark_results)
    
    # Speichern der Markdown-Zusammenfassung
    md_file = batch_dir / "benchmark_summary.md"
    md_file.write_text(md_table, encoding="utf-8")

    # Speichern der Rohdaten als JSON
    json_file = batch_dir / "benchmark_summary.json"
    json_file.write_text(json.dumps(benchmark_results, indent=2), encoding="utf-8")

    print("\n==================================================")
    print(f" BENCHMARK ABGESCHLOSSEN (Gesamtdauer: {total_time:.2f}s)")
    print("==================================================\n")
    print(md_table)
    print(f"\n[Report gespeichert unter: {md_file}]")


if __name__ == "__main__":
    main()