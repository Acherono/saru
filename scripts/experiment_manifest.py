from __future__ import annotations

import json
import platform
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


SCHEMA_VERSION = "1.0"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def generate_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{uuid.uuid4().hex[:12]}"


def create_unique_output_directory(
    base_dir: Path | str,
    dataset: str,
    model: str,
    *,
    run_id: Optional[str] = None,
) -> tuple[Path, str]:
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)

    for _ in range(100):
        candidate_run_id = run_id or generate_run_id()
        safe_dataset = dataset.replace("/", "_").replace("\\", "_")
        safe_model = model.replace("/", "_").replace("\\", "_")
        run_dir = base / safe_dataset / safe_model / candidate_run_id
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir, candidate_run_id
        except FileExistsError:
            if run_id is not None:
                raise FileExistsError(
                    f"Experiment run ID '{candidate_run_id}' already exists at '{run_dir}'."
                )

    raise FileExistsError(
        f"Could not allocate a unique experiment directory beneath '{base}'."
    )


@dataclass
class ExperimentManifest:
    schema_version: str = SCHEMA_VERSION
    run_id: str = ""
    created_at: str = ""
    status: str = "INITIALIZED"
    dataset: str = ""
    sequence: Optional[str] = None
    model: str = ""
    model_version: Optional[str] = None
    checkpoint: Optional[str] = None
    evaluation_manifest_id: Optional[str] = None
    evaluation_manifest_path: Optional[str] = None
    input_data: dict[str, Any] = field(default_factory=dict)
    model_configuration: dict[str, Any] = field(default_factory=dict)
    execution_environment: dict[str, Any] = field(default_factory=dict)
    evaluation_configuration: dict[str, Any] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def update_status(
        self,
        status: str,
        *,
        error: Optional[str] = None,
        result_artifacts: Optional[list[str]] = None,
        output_directory: Optional[Path | str] = None,
    ) -> None:
        self.status = status
        self.error = error
        self.results["completion_status"] = status
        self.results["error_information"] = error
        if output_directory is not None:
            self.results["output_directory"] = str(output_directory)
        if result_artifacts is not None:
            self.results["result_artifacts"] = result_artifacts

    def save(self, path: Path | str) -> Path:
        manifest_path = Path(path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return manifest_path

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExperimentManifest":
        return cls(
            schema_version=str(payload.get("schema_version", SCHEMA_VERSION)),
            run_id=str(payload.get("run_id", "")),
            created_at=str(payload.get("created_at", "")),
            status=str(payload.get("status", "UNKNOWN")),
            dataset=str(payload.get("dataset", "")),
            sequence=payload.get("sequence"),
            model=str(payload.get("model", "")),
            model_version=payload.get("model_version"),
            checkpoint=payload.get("checkpoint"),
            evaluation_manifest_id=payload.get("evaluation_manifest_id"),
            evaluation_manifest_path=payload.get("evaluation_manifest_path"),
            input_data=dict(payload.get("input_data") or {}),
            model_configuration=dict(payload.get("model_configuration") or {}),
            execution_environment=dict(payload.get("execution_environment") or {}),
            evaluation_configuration=dict(payload.get("evaluation_configuration") or {}),
            results=dict(payload.get("results") or {}),
            error=payload.get("error"),
        )

    @classmethod
    def load(cls, path: Path | str) -> "ExperimentManifest":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Experiment manifest JSON must contain an object.")
        return cls.from_dict(payload)


def build_execution_environment(device: Optional[str]) -> dict[str, Any]:
    try:
        import torch

        pytorch_version: Optional[str] = torch.__version__
    except Exception:
        pytorch_version = None

    return {
        "device": device if device is not None else "auto",
        "precision": None,
        "python_version": platform.python_version(),
        "pytorch_version": pytorch_version,
        "operating_system": platform.platform(),
        "hardware": {
            "machine": platform.machine() or None,
            "processor": platform.processor() or None,
        },
    }


def build_model_configuration(
    runner_name: str,
    *,
    image_resolution: Optional[int] = None,
) -> dict[str, Any]:
    if runner_name == "dust3r":
        return {
            "checkpoint": "NAVER/DUSt3R_ViTLarge_BaseDecoder_512",
            "schedule": "linear",
            "iterations": 300,
            "preprocessing": {"resize": "official long side 512", "crop": "official 512 center crop"},
            "confidence": None,
            "point_cloud_filtering": None,
        }
    if runner_name == "mast3r":
        return {
            "checkpoint": "checkpoints/mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth",
            "iterations": 200,
            "preprocessing": {"resize": "official DUSt3R 512", "pair_graph": "complete"},
            "confidence": None,
            "point_cloud_filtering": None,
        }
    if runner_name == "vggt":
        return {
            "checkpoint": "facebook/VGGT-1B",
            "preprocessing": {"loader": "official VGGT", "target_size": None},
            "confidence": "world_points_conf when available",
            "point_cloud_filtering": None,
        }
    if runner_name == "vggt_omega":
        return {
            "checkpoint": "checkpoints/vggt-omega/vggt_omega_1b_512.pt",
            "preprocessing": {"mode": "balanced", "image_resolution": image_resolution or 512, "patch_size": 16},
            "confidence": "depth_conf",
            "point_cloud_filtering": {"filter_nonpositive_depth": True},
        }
    return {
        "preprocessing": None,
        "confidence": None,
        "point_cloud_filtering": None,
    }


def create_experiment_manifest(
    *,
    run_id: str,
    dataset: str,
    sequence: Optional[str],
    model: str,
    checkpoint: Optional[str],
    data_root: Path,
    frame_ids: list[int],
    frame_count: int,
    frame_selection: dict[str, Any],
    ground_truth: dict[str, Any],
    image_dimensions: list[list[int]],
    model_configuration: dict[str, Any],
    execution_environment: dict[str, Any],
    evaluation_configuration: dict[str, Any],
    evaluation_manifest_id: Optional[str] = None,
    evaluation_manifest_path: Optional[Path | str] = None,
) -> ExperimentManifest:
    return ExperimentManifest(
        run_id=run_id,
        created_at=utc_now(),
        status="INITIALIZED",
        dataset=dataset,
        sequence=sequence,
        model=model,
        model_version=None,
        checkpoint=checkpoint,
        evaluation_manifest_id=evaluation_manifest_id,
        evaluation_manifest_path=(str(evaluation_manifest_path) if evaluation_manifest_path is not None else None),
        input_data={
            "dataset_root": str(data_root),
            "dataset_identifier": dataset,
            "selected_frame_ids": frame_ids,
            "frame_count": frame_count,
            "frame_selection": frame_selection,
            "ground_truth_availability": ground_truth,
            "image_dimensions": image_dimensions,
        },
        model_configuration=model_configuration,
        execution_environment=execution_environment,
        evaluation_configuration=evaluation_configuration,
        results={
            "output_directory": None,
            "result_artifacts": [],
            "completion_status": "INITIALIZED",
            "error_information": None,
        },
    )
