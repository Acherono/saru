"""
Modell-Adapter: verbindet dataset_loader.FrameSample-Listen mit den
verschiedenen Rekonstruktions-Repos ueber eine einheitliche Schnittstelle.

Jeder Runner implementiert: run(samples: List[FrameSample]) -> ReconstructionResult
Damit sind Latenz, Punktwolke und Posen aller Methoden direkt vergleichbar
(Grundlage fuer das Effizienz-Bewertungsraster).

Bisher implementiert: VGGT. DUSt3R/MASt3R/MASt3R-SLAM/VGGT-Omega folgen
demselben Muster - Runner-Klasse ergaenzen, Rest (Timing, Speichern) bleibt gleich.
"""
from __future__ import annotations
import time
import json
import sys
from contextlib import nullcontext
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dataset_loader import FrameSample


@dataclass
class ReconstructionResult:
    """Einheitliches Ausgabeformat aller Runner.

    Canonical project contract:
    - camera_poses: (N, 4, 4) homogeneous camera-to-world SE(3) matrices
    - frame_ids: list of stable dataset frame IDs in the same order as camera_poses
    - translation is the camera center expressed in world coordinates
    - coordinate convention: OpenCV / world Cartesian, camera-to-world transform
    """
    method: str
    frame_ids: List[int]
    camera_poses: Optional[np.ndarray]   # (N, 4, 4) SE(3), None falls Methode keine liefert
    point_cloud: Optional[np.ndarray]    # (M, 3)
    confidence: Optional[np.ndarray]     # (M,) oder (N, H, W), methodenabhaengig
    inference_time_s: float
    device: str
    num_frames: int
    extra: dict  # methodenspezifische Rohdaten fuer Debugging (nicht fuer den Vergleich)
    point_frame_ids: Optional[np.ndarray] = None  # Stable frame ID for each point row

    def __post_init__(self):
        frame_id_array = np.asarray(self.frame_ids)
        if frame_id_array.ndim != 1:
            raise ValueError(
                f"[ReconstructionResult] frame_ids must be one-dimensional, got {frame_id_array.shape}."
            )
        if np.issubdtype(frame_id_array.dtype, np.bool_) or not np.issubdtype(frame_id_array.dtype, np.integer):
            raise ValueError(
                f"[ReconstructionResult] frame_ids must contain integer identifiers, got dtype {frame_id_array.dtype}."
            )
        normalized_frame_ids = [int(frame_id) for frame_id in frame_id_array]
        if len(set(normalized_frame_ids)) != len(normalized_frame_ids):
            duplicates = sorted(
                frame_id for frame_id in set(normalized_frame_ids)
                if normalized_frame_ids.count(frame_id) > 1
            )
            raise ValueError(
                f"[ReconstructionResult] Duplicate prediction frame IDs are not allowed: {duplicates}."
            )
        if len(normalized_frame_ids) != self.num_frames:
            raise ValueError(
                f"[ReconstructionResult] frame_ids ({len(normalized_frame_ids)}) and num_frames ({self.num_frames}) must match."
            )
        self.frame_ids = normalized_frame_ids

        if self.camera_poses is not None:
            if self.camera_poses.ndim == 2 and self.camera_poses.shape == (4, 4):
                self.camera_poses = self.camera_poses[np.newaxis, ...]
            if self.camera_poses.ndim != 3 or self.camera_poses.shape[1:] != (4, 4):
                raise ValueError(
                    f"[ReconstructionResult] Expected camera_poses with shape (N, 4, 4), got {self.camera_poses.shape}."
                )
            if len(self.frame_ids) != len(self.camera_poses):
                raise ValueError(
                    f"[ReconstructionResult] frame_ids ({len(self.frame_ids)}) and camera_poses ({len(self.camera_poses)}) must match."
                )
            for i, pose in enumerate(self.camera_poses):
                validate_homogeneous_pose(pose, context=f"camera_poses[{i}]")
        if self.point_frame_ids is not None:
            ids = np.asarray(self.point_frame_ids)
            if ids.ndim != 1:
                raise ValueError(
                    f"[ReconstructionResult] point_frame_ids must be one-dimensional, got {ids.shape}."
                )
            if self.point_cloud is not None:
                if len(ids) != len(self.point_cloud):
                    raise ValueError(
                        f"[ReconstructionResult] point_frame_ids ({len(ids)}) and point_cloud ({len(self.point_cloud)}) must match."
                    )
                if self.confidence is not None and len(ids) != len(self.confidence):
                    raise ValueError(
                        f"[ReconstructionResult] point_frame_ids ({len(ids)}) and confidence ({len(self.confidence)}) must match."
                    )
                frame_id_set = set(int(frame_id) for frame_id in self.frame_ids)
                unknown_ids = sorted(set(int(frame_id) for frame_id in ids) - frame_id_set)
                if unknown_ids:
                    raise ValueError(
                        f"[ReconstructionResult] point_frame_ids contain unknown frame IDs: {unknown_ids}."
                    )

    def save(self, out_dir: Path, metadata: Optional[dict] = None) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / f"{self.method}_result.npz",
            frame_ids=np.array(self.frame_ids),
            camera_poses=self.camera_poses if self.camera_poses is not None else np.array([]),
            point_cloud=self.point_cloud if self.point_cloud is not None else np.array([]),
            confidence=self.confidence if self.confidence is not None else np.array([]),
            point_frame_ids=(
                self.point_frame_ids
                if self.point_frame_ids is not None
                else np.array([], dtype=np.int64)
            ),
        )
        meta = {
            "method": self.method,
            "inference_time_s": self.inference_time_s,
            "device": self.device,
            "num_frames": self.num_frames,
        }
        if metadata:
            meta.update(metadata)
        (out_dir / f"{self.method}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def validate_homogeneous_pose(pose: np.ndarray, *, context: str = "pose") -> np.ndarray:
    """Validate and return a camera-to-world SE(3) matrix.

    The project canonical contract is camera-to-world, represented as a homogeneous
    matrix with shape (4, 4):
        [R  t]
        [0  1]

    R is a valid 3x3 rotation matrix and translation t is the camera center in world
    coordinates. The underlying coordinate convention is the standard Cartesian OpenCV
    frame (x-right, y-down, z-forward for image coordinates), but the transform is
    expressed in the world frame as camera-to-world.
    """
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"[{context}] expected a 4x4 homogeneous pose, got {pose.shape}.")
    if not np.all(np.isfinite(pose)):
        raise ValueError(f"[{context}] contains non-finite values.")
    if not np.allclose(pose[3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-6, rtol=1e-6):
        raise ValueError(f"[{context}] has an invalid homogeneous last row: {pose[3, :].tolist()}")
    R = pose[:3, :3]
    if R.shape != (3, 3):
        raise ValueError(f"[{context}] has invalid rotation shape: {R.shape}.")
    ortho = R.T @ R
    if not np.allclose(ortho, np.eye(3), atol=1e-5, rtol=1e-5):
        raise ValueError(f"[{context}] rotation is not orthonormal.")
    if not np.isclose(np.linalg.det(R), 1.0, atol=1e-5, rtol=1e-5):
        raise ValueError(f"[{context}] rotation determinant is not approximately +1.")
    return pose


def normalize_camera_poses(
    poses: Optional[np.ndarray | List[np.ndarray]],
    *,
    input_convention: str,
) -> Optional[np.ndarray]:
    """Normalize model pose outputs into the project canonical camera-to-world contract.

    Accepted inputs:
    - (N, 4, 4) camera-to-world matrices
    - (N, 3, 4) extrinsics without homogeneous bottom row
    - (N, 4, 4) world-to-camera matrices when input_convention='world_to_camera'
    - (N, 3, 4) world-to-camera extrinsics when input_convention='world_to_camera'

    The project canonical output is always the camera-to-world transformation with
    matrix layout [R | t; 0 | 1].
    """
    if poses is None:
        return None

    arr = np.asarray(poses, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 4, 4), dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (4, 4):
        arr = arr[np.newaxis, ...]
    if arr.ndim == 3 and arr.shape[-2:] == (3, 4):
        hom = np.zeros((arr.shape[0], 4, 4), dtype=np.float64)
        hom[:, :3, :4] = arr
        hom[:, 3, 3] = 1.0
        arr = hom
    elif arr.ndim == 3 and arr.shape[-2:] == (4, 4):
        pass
    else:
        raise ValueError(
            f"[normalize_camera_poses] Expected pose arrays with shape (N, 4, 4) or (N, 3, 4), got {arr.shape}."
        )

    if input_convention not in {"camera_to_world", "world_to_camera"}:
        raise ValueError(
            f"[normalize_camera_poses] Unsupported input convention '{input_convention}'."
        )

    normalized = np.zeros_like(arr, dtype=np.float64)
    for i, pose in enumerate(arr):
        if not np.all(np.isfinite(pose)):
            raise ValueError(f"[normalize_camera_poses] Pose {i} contains non-finite values.")
        matrix = pose.copy()
        if input_convention == "world_to_camera":
            R_wc = matrix[:3, :3]
            t_wc = matrix[:3, 3]
            R_cw = R_wc.T
            t_cw = -R_cw @ t_wc
            matrix = np.eye(4, dtype=np.float64)
            matrix[:3, :3] = R_cw
            matrix[:3, 3] = t_cw
        validated = validate_homogeneous_pose(matrix, context=f"pose[{i}]")
        normalized[i] = validated

    return normalized


class BaseRunner:
    method_name: str = "base"

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def run(self, samples: List[FrameSample]) -> ReconstructionResult:
        raise NotImplementedError

    def _time_block(self):
        """Kontextmanager-Ersatz: liefert Start-Callback, das bei GPU auf Sync wartet."""
        if self.device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    def _elapsed(self, t0: float) -> float:
        if self.device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - t0


class VGGTRunner(BaseRunner):
    """
    Adapter fuer facebookresearch/vggt.
    Erwartet, dass das Repo als Package importierbar ist (repos/vggt im PYTHONPATH
    bzw. via `pip install -e .` im vggt-Repo installiert).
    """
    method_name = "vggt"

    def __init__(
        self,
        device: Optional[str] = None,
        checkpoint: str = "facebook/VGGT-1B",
        local_checkpoint: Optional[str] = None,
    ):
        super().__init__(device)
        selected_checkpoint = local_checkpoint if local_checkpoint is not None else checkpoint
        self.checkpoint = str(selected_checkpoint)
        self.vggt_source = self._resolve_vggt_source()
        VGGT = self._load_vggt_class()
        self.model = self._load_vggt_model(
            VGGT,
            selected_checkpoint,
            force_local=local_checkpoint is not None,
        ).to(self.device)
        self.model.eval()
        self.dtype = (
            torch.bfloat16
            if self.device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
            else torch.float16 if self.device == "cuda" else torch.float32
        )

    @staticmethod
    def _resolve_vggt_source() -> Path:
        workspace = Path(__file__).resolve().parents[1]
        source = workspace / "repos" / "vggt"
        if not (source / "vggt" / "models" / "vggt.py").is_file():
            raise ImportError(
                f"[VGGTRunner] Official VGGT source not found at {source}."
            )
        source_str = str(source)
        if source_str not in sys.path:
            sys.path.insert(0, source_str)

        loaded_vggt = sys.modules.get("vggt")
        if loaded_vggt is not None:
            package_file = getattr(loaded_vggt, "__file__", None)
            if package_file:
                try:
                    package_origin = Path(package_file).resolve()
                    package_origin.relative_to(source)
                except (ValueError, OSError):
                    for module_name in list(sys.modules):
                        if module_name == "vggt" or module_name.startswith("vggt."):
                            del sys.modules[module_name]
        return source

    def _load_vggt_class(self):
        try:
            from vggt.models.vggt import VGGT
        except Exception as exc:
            raise ImportError(
                f"[VGGTRunner] Could not import official VGGT class from {self.vggt_source}: {exc}"
            ) from exc
        return VGGT

    def _load_vggt_model(self, VGGT, checkpoint, force_local: bool = False):
        checkpoint_str = str(checkpoint)
        checkpoint_path = Path(checkpoint_str).expanduser()

        if not checkpoint_path.is_absolute():
            workspace_checkpoint = Path(__file__).resolve().parents[1] / checkpoint_path
            if workspace_checkpoint.exists():
                checkpoint_path = workspace_checkpoint

        if force_local and not checkpoint_path.exists():
            raise FileNotFoundError(
                f"[VGGTRunner] VGGT local checkpoint not found: {checkpoint_path}"
            )

        if checkpoint_path.is_dir():
            try:
                return VGGT.from_pretrained(
                    str(checkpoint_path),
                    local_files_only=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"[VGGTRunner] Failed to load local VGGT directory checkpoint "
                    f"'{checkpoint_path}': {exc}"
                ) from exc

        if (
            checkpoint_path.is_absolute()
            or checkpoint_path.suffix
            or str(checkpoint).startswith((".", "checkpoints/", "checkpoints\\"))
        ):
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"[VGGTRunner] VGGT local checkpoint not found: {checkpoint_path}"
                )

            try:
                model = VGGT()
            except Exception as exc:
                raise RuntimeError(
                    f"[VGGTRunner] Could not instantiate VGGT before loading '{checkpoint_path}': {exc}"
                ) from exc

            if checkpoint_path.suffix == ".safetensors":
                try:
                    from safetensors.torch import load_file
                    state_dict = load_file(str(checkpoint_path), device="cpu")
                except Exception as exc:
                    raise RuntimeError(
                        f"[VGGTRunner] Invalid safetensors checkpoint '{checkpoint_path}': {exc}"
                    ) from exc
            elif checkpoint_path.suffix in {".pt", ".pth", ".bin"}:
                try:
                    checkpoint_data = torch.load(
                        str(checkpoint_path),
                        map_location="cpu",
                        weights_only=True,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"[VGGTRunner] Invalid or incompatible PyTorch checkpoint "
                        f"'{checkpoint_path}': {exc}"
                    ) from exc
                if isinstance(checkpoint_data, dict):
                    state_dict = (
                        checkpoint_data.get("model")
                        or checkpoint_data.get("state_dict")
                        or checkpoint_data.get("weights")
                        or checkpoint_data
                    )
                else:
                    raise RuntimeError(
                        f"[VGGTRunner] Unsupported checkpoint payload type "
                        f"'{type(checkpoint_data).__name__}' in '{checkpoint_path}'."
                    )
            else:
                raise ValueError(
                    f"[VGGTRunner] Unsupported checkpoint format '{checkpoint_path.suffix}' "
                    f"for '{checkpoint_path}'. Use a local directory, .safetensors, .pt, .pth, or .bin."
                )

            if not isinstance(state_dict, dict):
                raise RuntimeError(
                    f"[VGGTRunner] Expected a state dictionary in '{checkpoint_path}', "
                    f"got {type(state_dict).__name__}."
                )

            try:
                model.load_state_dict(state_dict, strict=True)
            except Exception as exc:
                raise RuntimeError(
                    f"[VGGTRunner] Checkpoint '{checkpoint_path}' is incompatible with VGGT: {exc}"
                ) from exc
            return model

        try:
            return VGGT.from_pretrained(checkpoint_str)
        except Exception as exc:
            raise RuntimeError(
                f"[VGGTRunner] Failed to load default VGGT checkpoint '{checkpoint_str}'. "
                f"Provide a local directory or checkpoint file explicitly: {exc}"
            ) from exc

    @staticmethod
    def _validate_world_points(world_points, world_points_conf, num_frames):
        if world_points is None:
            raise ValueError("[VGGTRunner] Required model output 'world_points' is missing.")
        if not torch.is_tensor(world_points):
            raise TypeError("[VGGTRunner] 'world_points' must be a torch.Tensor.")

        pts = world_points.detach().float().cpu().numpy()
        if pts.ndim == 5:
            if pts.shape[0] != 1:
                raise ValueError(
                    f"[VGGTRunner] Expected batch size 1 for world_points, got {pts.shape[0]}."
                )
            pts = pts[0]
        if pts.ndim != 4 or pts.shape[-1] != 3:
            raise ValueError(
                f"[VGGTRunner] Expected world_points with shape (S,H,W,3), got {pts.shape}."
            )
        if pts.shape[0] != num_frames:
            raise ValueError(
                f"[VGGTRunner] world_points frames ({pts.shape[0]}) do not match samples ({num_frames})."
            )
        if not np.all(np.isfinite(pts)):
            raise ValueError("[VGGTRunner] world_points contains NaN or Inf values.")

        confidence = None
        if world_points_conf is not None:
            if not torch.is_tensor(world_points_conf):
                raise TypeError("[VGGTRunner] 'world_points_conf' must be a torch.Tensor.")
            conf = world_points_conf.detach().float().cpu().numpy()
            if conf.ndim == 4:
                if conf.shape[0] != 1:
                    raise ValueError(
                        f"[VGGTRunner] Expected batch size 1 for world_points_conf, got {conf.shape[0]}."
                    )
                conf = conf[0]
            if conf.ndim != 3:
                raise ValueError(
                    f"[VGGTRunner] Expected world_points_conf with shape (S,H,W), got {conf.shape}."
                )
            if conf.shape != pts.shape[:3]:
                raise ValueError(
                    f"[VGGTRunner] world_points_conf shape {conf.shape} does not match world_points {pts.shape[:3]}.")
            if not np.all(np.isfinite(conf)):
                raise ValueError("[VGGTRunner] world_points_conf contains NaN or Inf values.")
            confidence = conf.reshape(-1)

        return pts.reshape(-1, 3), confidence

    @staticmethod
    def _decode_pose_output(pose_encoding, decoder, image_hw, num_frames):
        if not torch.is_tensor(pose_encoding):
            raise TypeError("[VGGTRunner] 'pose_enc' must be a torch.Tensor.")

        enc = pose_encoding.detach()
        if enc.ndim == 2:
            enc = enc.unsqueeze(0)
        if enc.ndim != 3 or enc.shape[-1] != 9:
            raise ValueError(
                f"[VGGTRunner] Expected pose_enc with shape (B,S,9), got {tuple(enc.shape)}."
            )
        if enc.shape[0] != 1:
            raise ValueError(
                f"[VGGTRunner] Expected pose encoding batch size 1, got {enc.shape[0]}."
            )
        if enc.shape[1] != num_frames:
            raise ValueError(
                f"[VGGTRunner] pose_enc frames ({enc.shape[1]}) do not match samples ({num_frames})."
            )
        if not torch.isfinite(enc).all():
            raise ValueError("[VGGTRunner] pose_enc contains NaN or Inf values.")

        try:
            extrinsics, _ = decoder(enc, image_hw)
        except Exception as exc:
            raise RuntimeError(f"[VGGTRunner] Could not decode VGGT pose_enc: {exc}") from exc

        ext = extrinsics.detach().float().cpu().numpy()
        if ext.ndim == 4:
            if ext.shape[0] != 1:
                raise ValueError(
                    f"[VGGTRunner] Decoded extrinsics batch size must be 1, got {ext.shape[0]}."
                )
            ext = ext[0]
        if ext.ndim != 3 or ext.shape[-2:] != (3, 4):
            raise ValueError(
                f"[VGGTRunner] Decoded extrinsics must have shape (S,3,4), got {ext.shape}."
            )
        if ext.shape[0] != num_frames:
            raise ValueError(
                f"[VGGTRunner] Decoded pose frames ({ext.shape[0]}) do not match samples ({num_frames})."
            )
        if not np.all(np.isfinite(ext)):
            raise ValueError("[VGGTRunner] Decoded VGGT extrinsics contain NaN or Inf values.")
        return ext

    def run(self, samples: List[FrameSample]) -> ReconstructionResult:
        if not samples:
            raise ValueError("[VGGTRunner] No input frames were provided.")

        try:
            from vggt.utils.load_fn import load_and_preprocess_images
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        except Exception as exc:
            raise ImportError(
                f"[VGGTRunner] Could not import official VGGT preprocessing or pose decoder "
                f"from {self.vggt_source}: {exc}"
            ) from exc

        image_paths = [str(s.image_path) for s in samples]
        images = load_and_preprocess_images(image_paths)
        if not torch.is_tensor(images):
            raise TypeError("[VGGTRunner] Preprocessed images must be a torch.Tensor.")
        if images.ndim != 4 or images.shape[0] != len(samples) or images.shape[1] != 3:
            raise ValueError(
                f"[VGGTRunner] Preprocessed images must have shape (N,3,H,W), got {tuple(images.shape)}."
            )
        if not torch.isfinite(images).all():
            raise ValueError("[VGGTRunner] Preprocessed images contain NaN or Inf values.")
        images = images.to(self.device)

        autocast_ctx = (
            torch.cuda.amp.autocast(dtype=self.dtype) if self.device == "cuda" else nullcontext()
        )

        t0 = self._time_block()
        with torch.no_grad(), autocast_ctx:
            predictions = self.model(images)
        dt = self._elapsed(t0)

        if not isinstance(predictions, dict):
            raise TypeError(
                f"[VGGTRunner] VGGT forward returned {type(predictions).__name__}; expected dict."
            )
        if "pose_enc" not in predictions:
            raise ValueError("[VGGTRunner] Required model output 'pose_enc' is missing.")

        extrinsics = self._decode_pose_output(
            predictions["pose_enc"],
            pose_encoding_to_extri_intri,
            images.shape[-2:],
            len(samples),
        )
        camera_poses = normalize_camera_poses(
            extrinsics,
            input_convention="world_to_camera",
        )

        point_cloud, confidence = self._validate_world_points(
            predictions.get("world_points"),
            predictions.get("world_points_conf"),
            len(samples),
        )

        return ReconstructionResult(
            method=self.method_name,
            frame_ids=[s.frame_id for s in samples],
            camera_poses=camera_poses,
            point_cloud=point_cloud,
            confidence=confidence,
            inference_time_s=dt,
            device=self.device,
            num_frames=len(samples),
            extra={"checkpoint": self.checkpoint},
        )


# ---------------------------------------------------------------------------
# CPU-Funktionscheck (kleine Anzahl Frames, keine Benchmark-Aussage)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from dataset_loader import ZurichMAVLoader

    loader = ZurichMAVLoader("data/zurich_mav")
    samples = loader.get_sequence(max_frames=3, target_size=(384, 288))
    if not samples:
        print("Keine Frames gefunden - Pfad pruefen.")
    else:
        runner = VGGTRunner()
        print(f"Device: {runner.device}")
        result = runner.run(samples)
        print(f"Inferenzzeit: {result.inference_time_s:.2f}s | Punkte: "
              f"{0 if result.point_cloud is None else result.point_cloud.shape[0]}")
        result.save(Path("outputs/zurich_mav"))


# ---------------------------------------------------------------------------
# VGGT-Omega Runner (Meta AI / Oxford VGG)
# ---------------------------------------------------------------------------
class VGGTOmegaRunner(BaseRunner):
    """
    Adapter für facebookresearch/vggt-omega.
    Basiert auf der VGGT-Architektur, nutzt jedoch Register Attention und optimierte Memory-Effizienz.
    """
    method_name = "vggt_omega"

    @staticmethod
    def _validate_cached_omega_modules(omega_source: Path) -> None:
        for module_name, module in list(sys.modules.items()):
            if module_name != "vggt_omega" and not module_name.startswith("vggt_omega."):
                continue
            if module is None:
                continue

            origins = []
            cached_file = getattr(module, "__file__", None)
            if cached_file:
                origins.append(Path(cached_file).resolve())

            for path_attr in (
                getattr(module, "__path__", None),
                getattr(getattr(module, "__spec__", None), "submodule_search_locations", None),
            ):
                if path_attr is not None:
                    origins.extend(Path(path).resolve() for path in path_attr)

            if not origins:
                raise ImportError(
                    f"[VGGTOmegaRunner] Cached Omega module '{module_name}' does not expose "
                    f"a resolvable origin; expected it beneath '{omega_source}'."
                )

            for origin in origins:
                try:
                    origin.relative_to(omega_source)
                except (ValueError, OSError) as exc:
                    raise ImportError(
                        f"[VGGTOmegaRunner] Cached Omega module '{module_name}' resolves to "
                        f"'{origin}', outside '{omega_source}'. Restart the Python process "
                        "or resolve the import conflict."
                    ) from exc

    @staticmethod
    def _resolve_omega_source() -> Path:
        omega_source = Path(__file__).resolve().parents[1] / "repos" / "vggt-omega"
        if not (omega_source / "vggt_omega" / "models" / "vggt_omega.py").is_file():
            raise ImportError(
                f"[VGGTOmegaRunner] Official VGGT-Omega source not found at {omega_source}."
            )

        VGGTOmegaRunner._validate_cached_omega_modules(omega_source)
        return omega_source

    @classmethod
    def _import_omega_models(cls, omega_source: Path):
        omega_source_str = str(omega_source)
        if omega_source_str not in sys.path:
            sys.path.insert(0, omega_source_str)
        try:
            from vggt_omega.models import VGGTOmega
            cls._validate_cached_omega_modules(omega_source)
            package_file = getattr(sys.modules.get("vggt_omega"), "__file__", None)
            if package_file:
                try:
                    package_origin = Path(package_file).resolve()
                    package_origin.relative_to(omega_source)
                except (ValueError, OSError) as exc:
                    raise ImportError(
                        f"[VGGTOmegaRunner] Imported vggt_omega from '{package_file}', outside "
                        f"'{omega_source}'. Restart the Python process or resolve the import conflict."
                    ) from exc
            return VGGTOmega
        except ImportError:
            raise
        except Exception as exc:
            raise ImportError(
                f"[VGGTOmegaRunner] Could not import official VGGTOmega from {omega_source}: {exc}"
            ) from exc

    def __init__(
        self,
        device: Optional[str] = None,
        checkpoint: Optional[str] = None,
        local_checkpoint: Optional[str] = None,
        image_resolution: int = 512,
        preprocessing_mode: str = "balanced",
    ):
        super().__init__(device)
        if device is not None and device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("[VGGTOmegaRunner] CUDA was requested but is unavailable.")

        omega_source = self._resolve_omega_source()

        selected = local_checkpoint if local_checkpoint is not None else checkpoint
        if selected is None:
            selected = str(
                Path(__file__).resolve().parents[1]
                / "checkpoints"
                / "vggt-omega"
                / "vggt_omega_1b_512.pt"
            )
        checkpoint_path = Path(selected).expanduser()
        if not checkpoint_path.is_absolute():
            workspace_checkpoint = Path(__file__).resolve().parents[1] / checkpoint_path
            if workspace_checkpoint.exists():
                checkpoint_path = workspace_checkpoint
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"[VGGTOmegaRunner] VGGT-Omega local checkpoint not found: {checkpoint_path}"
            )

        try:
            VGGTOmega = self._import_omega_models(omega_source)
        except ImportError:
            raise
        except Exception as exc:
            raise ImportError(
                f"[VGGTOmegaRunner] Could not import official VGGTOmega from {omega_source}: {exc}"
            ) from exc

        try:
            checkpoint_data = torch.load(
                str(checkpoint_path),
                map_location="cpu",
                weights_only=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"[VGGTOmegaRunner] Invalid or incompatible VGGT-Omega checkpoint "
                f"'{checkpoint_path}': {exc}"
            ) from exc

        if isinstance(checkpoint_data, dict):
            state_dict = (
                checkpoint_data.get("model")
                or checkpoint_data.get("state_dict")
                or checkpoint_data.get("weights")
                or checkpoint_data
            )
        else:
            raise RuntimeError(
                f"[VGGTOmegaRunner] Unsupported checkpoint payload type "
                f"'{type(checkpoint_data).__name__}' in '{checkpoint_path}'."
            )
        if not isinstance(state_dict, dict):
            raise RuntimeError(
                f"[VGGTOmegaRunner] Expected a state dictionary in '{checkpoint_path}', "
                f"got {type(state_dict).__name__}."
            )

        try:
            model = VGGTOmega(
                patch_size=16,
                embed_dim=1024,
                enable_camera=True,
                enable_depth=True,
                enable_alignment=False,
                use_checkpoint=False,
                autocast=self.device == "cuda",
            )
        except Exception as exc:
            raise RuntimeError(
                f"[VGGTOmegaRunner] Could not instantiate official VGGTOmega: {exc}"
            ) from exc

        try:
            model.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise RuntimeError(
                f"[VGGTOmegaRunner] Checkpoint '{checkpoint_path}' is incompatible with VGGTOmega: {exc}"
            ) from exc

        self.checkpoint = str(checkpoint_path)
        self.image_resolution = int(image_resolution)
        self.preprocessing_mode = preprocessing_mode
        self.model = model.to(self.device)
        self.model.eval()

    @staticmethod
    def _decode_pose_output(pose_encoding, decoder, image_hw, num_frames):
        if not torch.is_tensor(pose_encoding):
            raise TypeError("[VGGTOmegaRunner] 'pose_enc' must be a torch.Tensor.")
        encoding = pose_encoding.detach()
        if encoding.ndim == 2:
            encoding = encoding.unsqueeze(0)
        if encoding.ndim != 3 or encoding.shape[-1] != 9:
            raise ValueError(
                f"[VGGTOmegaRunner] Expected pose_enc with shape (B,S,9), got {tuple(encoding.shape)}."
            )
        if encoding.shape[0] != 1:
            raise ValueError(
                f"[VGGTOmegaRunner] Expected pose encoding batch size 1, got {encoding.shape[0]}."
            )
        if encoding.shape[1] != num_frames:
            raise ValueError(
                f"[VGGTOmegaRunner] pose_enc frames ({encoding.shape[1]}) do not match samples ({num_frames})."
            )
        if not torch.isfinite(encoding).all():
            raise ValueError("[VGGTOmegaRunner] pose_enc contains NaN or Inf values.")

        extrinsics, intrinsics = decoder(encoding, image_hw, build_intrinsics=True)
        if intrinsics is None:
            raise ValueError("[VGGTOmegaRunner] Pose decoder did not return required intrinsics.")
        extrinsics_np = extrinsics.detach().float().cpu().numpy()
        intrinsics_np = intrinsics.detach().float().cpu().numpy()
        if extrinsics_np.ndim == 4:
            extrinsics_np = extrinsics_np[0]
        if intrinsics_np.ndim == 4:
            intrinsics_np = intrinsics_np[0]
        if extrinsics_np.shape != (num_frames, 3, 4):
            raise ValueError(
                f"[VGGTOmegaRunner] Extrinsics must have shape ({num_frames},3,4), got {extrinsics_np.shape}."
            )
        if intrinsics_np.shape != (num_frames, 3, 3):
            raise ValueError(
                f"[VGGTOmegaRunner] Intrinsics must have shape ({num_frames},3,3), got {intrinsics_np.shape}."
            )
        if not np.all(np.isfinite(extrinsics_np)) or not np.all(np.isfinite(intrinsics_np)):
            raise ValueError("[VGGTOmegaRunner] Extrinsics or intrinsics contain NaN or Inf values.")
        return extrinsics_np, intrinsics_np

    @staticmethod
    def _unproject_depth_points(depth, depth_conf, intrinsics, extrinsics, frame_ids=None):
        """Unproject Omega depth.

        Production calls provide one explicit frame ID per input frame. ``frame_ids=None``
        is retained only for low-level/internal tests and synthesizes frame-index IDs;
        it is never used by the production Omega runner.
        """
        depth_np = depth.detach().float().cpu().numpy() if torch.is_tensor(depth) else np.asarray(depth, dtype=np.float64)
        conf_np = depth_conf.detach().float().cpu().numpy() if torch.is_tensor(depth_conf) else np.asarray(depth_conf, dtype=np.float64)
        intrinsics_np = intrinsics.detach().float().cpu().numpy() if torch.is_tensor(intrinsics) else np.asarray(intrinsics, dtype=np.float64)
        extrinsics_np = extrinsics.detach().float().cpu().numpy() if torch.is_tensor(extrinsics) else np.asarray(extrinsics, dtype=np.float64)

        if intrinsics_np.ndim == 4:
            if intrinsics_np.shape[0] != 1:
                raise ValueError(
                    f"[VGGTOmegaRunner] Intrinsics batch size must be 1, got {intrinsics_np.shape[0]}."
                )
            intrinsics_np = intrinsics_np[0]
        if extrinsics_np.ndim == 4:
            if extrinsics_np.shape[0] != 1:
                raise ValueError(
                    f"[VGGTOmegaRunner] Extrinsics batch size must be 1, got {extrinsics_np.shape[0]}."
                )
            extrinsics_np = extrinsics_np[0]

        if depth_np.ndim == 5:
            if depth_np.shape[0] != 1:
                raise ValueError(
                    f"[VGGTOmegaRunner] Expected depth batch size 1, got {depth_np.shape[0]}."
                )
            depth_np = depth_np[0]
        if depth_np.ndim == 4:
            if depth_np.shape[-1] == 1:
                depth_np = depth_np[..., 0]
            elif depth_np.shape[0] == 1:
                depth_np = depth_np[0]
        if conf_np.ndim == 5:
            if conf_np.shape[0] != 1:
                raise ValueError(
                    f"[VGGTOmegaRunner] Expected confidence batch size 1, got {conf_np.shape[0]}."
                )
            conf_np = conf_np[0]
        if conf_np.ndim == 4:
            if conf_np.shape[-1] == 1:
                conf_np = conf_np[..., 0]
            elif conf_np.shape[0] == 1:
                conf_np = conf_np[0]

        if depth_np.ndim != 3:
            raise ValueError(f"[VGGTOmegaRunner] Depth must have shape (S,H,W) or (S,H,W,1), got {depth_np.shape}.")

        num_frames, height, width = depth_np.shape

        if frame_ids is not None:
            frame_id_array = np.asarray(frame_ids)
            if frame_id_array.ndim != 1:
                raise ValueError(
                    f"[VGGTOmegaRunner] frame_ids must be one-dimensional, got {frame_id_array.shape}."
                )
            if len(frame_id_array) < num_frames:
                raise ValueError(
                    f"[VGGTOmegaRunner] Too few frame IDs ({len(frame_id_array)}) for "
                    f"{num_frames} depth frames."
                )
            if len(frame_id_array) > num_frames:
                raise ValueError(
                    f"[VGGTOmegaRunner] Too many frame IDs ({len(frame_id_array)}) for "
                    f"{num_frames} depth frames."
                )

            if np.issubdtype(frame_id_array.dtype, np.integer) and not np.issubdtype(
                frame_id_array.dtype, np.bool_
            ):
                normalized_frame_ids = [int(frame_id) for frame_id in frame_id_array]
            elif np.issubdtype(frame_id_array.dtype, np.floating):
                if not np.all(np.isfinite(frame_id_array)) or not np.all(
                    frame_id_array == np.floor(frame_id_array)
                ):
                    raise ValueError(
                        "[VGGTOmegaRunner] frame_ids must contain finite integer identifiers."
                    )
                normalized_frame_ids = [int(frame_id) for frame_id in frame_id_array]
            else:
                raise ValueError(
                    "[VGGTOmegaRunner] frame_ids must contain integer identifiers; "
                    f"got dtype {frame_id_array.dtype}."
                )
            frame_ids = normalized_frame_ids

        if conf_np.shape != (num_frames, height, width):
            raise ValueError(
                f"[VGGTOmegaRunner] Depth confidence shape {conf_np.shape} does not match depth {(num_frames, height, width)}."
            )
        if intrinsics_np.shape != (num_frames, 3, 3):
            raise ValueError(
                f"[VGGTOmegaRunner] Intrinsics must have shape ({num_frames},3,3), got {intrinsics_np.shape}."
            )
        if extrinsics_np.shape != (num_frames, 3, 4):
            raise ValueError(
                f"[VGGTOmegaRunner] Extrinsics must have shape ({num_frames},3,4), got {extrinsics_np.shape}."
            )
        if not np.all(np.isfinite(depth_np)) or not np.all(np.isfinite(conf_np)):
            raise ValueError("[VGGTOmegaRunner] Depth or confidence contains NaN or Inf values.")

        for frame_index, extrinsic in enumerate(extrinsics_np):
            rotation = extrinsic[:, :3]
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=1e-5):
                raise ValueError(
                    f"[VGGTOmegaRunner] Extrinsics frame {frame_index} rotation is not orthonormal."
                )
            if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=1e-5):
                raise ValueError(
                    f"[VGGTOmegaRunner] Extrinsics frame {frame_index} rotation determinant is not +1."
                )

        y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
        camera_points = []
        world_points = []
        valid_confidences = []
        point_frame_ids = []

        for frame_index in range(num_frames):
            frame_depth = depth_np[frame_index]
            frame_conf = conf_np[frame_index]
            k = intrinsics_np[frame_index]
            extrinsic = extrinsics_np[frame_index]
            fx, fy = k[0, 0], k[1, 1]
            cx, cy = k[0, 2], k[1, 2]

            valid = (
                np.isfinite(frame_depth)
                & (frame_depth > 0)
                & np.isfinite(frame_conf)
                & (frame_conf >= 0)
            )
            z = frame_depth[valid]
            u = x[valid]
            v = y[valid]
            if z.size == 0:
                stable_id = (
                    int(frame_ids[frame_index])
                    if frame_ids is not None
                    else frame_index
                )
                raise ValueError(
                    f"[VGGTOmegaRunner] Frame {stable_id} has no valid positive depth points."
                )

            camera_xyz = np.stack([
                (u - cx) / fx * z,
                (v - cy) / fy * z,
                z,
            ], axis=-1)

            r_wc = extrinsic[:, :3]
            t_wc = extrinsic[:, 3]
            world_xyz = (r_wc.T @ (camera_xyz - t_wc).T).T
            world_points.append(world_xyz)
            camera_points.append(camera_xyz)
            valid_confidences.append(frame_conf[valid])
            stable_id = int(frame_ids[frame_index]) if frame_ids is not None else frame_index
            point_frame_ids.append(np.full(z.size, stable_id, dtype=np.int64))

        if not world_points:
            raise ValueError("[VGGTOmegaRunner] No valid positive depth values produced 3D points.")

        return (
            np.concatenate(world_points, axis=0),
            np.concatenate(valid_confidences, axis=0),
            np.concatenate(point_frame_ids, axis=0),
        )

    @staticmethod
    def _validate_prediction_spatial_contract(predictions, num_frames):
        required = ("pose_enc", "depth", "depth_conf", "images")
        missing = [key for key in required if key not in predictions]
        if missing:
            raise ValueError(
                f"[VGGTOmegaRunner] Missing required prediction outputs: {', '.join(missing)}."
            )

        prediction_images = predictions["images"]
        if not torch.is_tensor(prediction_images):
            raise TypeError("[VGGTOmegaRunner] predictions['images'] must be a torch.Tensor.")
        if prediction_images.ndim == 5:
            if prediction_images.shape[0] != 1:
                raise ValueError(
                    f"[VGGTOmegaRunner] Prediction images batch size must be 1, got {prediction_images.shape[0]}."
                )
            prediction_images = prediction_images[0]
        if prediction_images.ndim != 4:
            raise ValueError(
                f"[VGGTOmegaRunner] Prediction images must have shape (S,3,H,W), got {tuple(prediction_images.shape)}."
            )
        if prediction_images.shape[0] != num_frames:
            raise ValueError(
                f"[VGGTOmegaRunner] Prediction image frames ({prediction_images.shape[0]}) do not match samples ({num_frames})."
            )
        height, width = prediction_images.shape[-2:]

        depth = predictions["depth"]
        if not torch.is_tensor(depth):
            raise TypeError("[VGGTOmegaRunner] predictions['depth'] must be a torch.Tensor.")
        depth_np = depth.detach().float().cpu().numpy()
        if depth_np.ndim == 5:
            if depth_np.shape[0] != 1:
                raise ValueError(f"[VGGTOmegaRunner] Depth batch size must be 1, got {depth_np.shape[0]}.")
            depth_np = depth_np[0]
        if depth_np.ndim == 4 and depth_np.shape[-1] == 1:
            depth_np = depth_np[..., 0]
        if depth_np.ndim != 3:
            raise ValueError(f"[VGGTOmegaRunner] Depth must normalize to (S,H,W), got {depth_np.shape}.")
        if depth_np.shape != (num_frames, height, width):
            raise ValueError(
                f"[VGGTOmegaRunner] Depth shape {depth_np.shape} does not match processed images {(num_frames, height, width)}."
            )

        conf = predictions["depth_conf"]
        if not torch.is_tensor(conf):
            raise TypeError("[VGGTOmegaRunner] predictions['depth_conf'] must be a torch.Tensor.")
        conf_np = conf.detach().float().cpu().numpy()
        if conf_np.ndim == 5:
            if conf_np.shape[0] != 1:
                raise ValueError(f"[VGGTOmegaRunner] Depth confidence batch size must be 1, got {conf_np.shape[0]}.")
            conf_np = conf_np[0]
        if conf_np.ndim == 4:
            if conf_np.shape[0] == 1:
                conf_np = conf_np[0]
            elif conf_np.shape[-1] == 1:
                conf_np = conf_np[..., 0]
        if conf_np.shape != (num_frames, height, width):
            raise ValueError(
                f"[VGGTOmegaRunner] Depth confidence shape {conf_np.shape} does not match processed images {(num_frames, height, width)}."
            )

    def run(self, samples: List[FrameSample]) -> ReconstructionResult:
        if not samples:
            raise ValueError("[VGGTOmegaRunner] No input frames were provided.")

        try:
            from vggt_omega.utils.load_fn import load_and_preprocess_images
            from vggt_omega.utils.pose_enc import encoding_to_camera
        except Exception as exc:
            raise ImportError(
                "[VGGTOmegaRunner] Could not import official VGGT-Omega preprocessing or pose decoder: "
                f"{exc}"
            ) from exc

        image_paths = [str(s.image_path) for s in samples]
        if self.preprocessing_mode not in {"balanced", "max_size"}:
            raise ValueError(
                f"[VGGTOmegaRunner] Unsupported Omega preprocessing mode '{self.preprocessing_mode}'."
            )
        images = load_and_preprocess_images(
            image_paths,
            mode=self.preprocessing_mode,
            image_resolution=self.image_resolution,
            patch_size=16,
        )
        if not torch.is_tensor(images):
            raise TypeError("[VGGTOmegaRunner] Preprocessed images must be a torch.Tensor.")
        if images.ndim != 4 or images.shape[0] != len(samples) or images.shape[1] != 3:
            raise ValueError(
                f"[VGGTOmegaRunner] Preprocessed images must have shape (N,3,H,W), got {tuple(images.shape)}."
            )
        if not torch.isfinite(images).all():
            raise ValueError("[VGGTOmegaRunner] Preprocessed images contain NaN or Inf values.")
        images = images.to(self.device)

        t0 = self._time_block()
        with torch.inference_mode():
            predictions = self.model(images)
        dt = self._elapsed(t0)

        if not isinstance(predictions, dict):
            raise TypeError(
                f"[VGGTOmegaRunner] Forward returned {type(predictions).__name__}; expected dict."
            )
        self._validate_prediction_spatial_contract(predictions, len(samples))
        required = ("pose_enc", "depth", "depth_conf", "images")
        missing = [key for key in required if key not in predictions]
        if missing:
            raise ValueError(
                f"[VGGTOmegaRunner] Missing required prediction outputs: {', '.join(missing)}."
            )

        extrinsics, intrinsics = self._decode_pose_output(
            predictions["pose_enc"],
            encoding_to_camera,
            predictions["images"].shape[-2:],
            len(samples),
        )
        camera_poses = normalize_camera_poses(
            extrinsics,
            input_convention="world_to_camera",
        )
        point_cloud, confidence, point_frame_ids = self._unproject_depth_points(
            predictions["depth"],
            predictions["depth_conf"],
            intrinsics,
            extrinsics,
            frame_ids=[s.frame_id for s in samples],
        )

        return ReconstructionResult(
            method=self.method_name,
            frame_ids=[s.frame_id for s in samples],
            camera_poses=camera_poses,
            point_cloud=point_cloud,
            confidence=confidence,
            inference_time_s=dt,
            device=self.device,
            num_frames=len(samples),
            extra={
                "checkpoint": self.checkpoint,
                "preprocessing_mode": self.preprocessing_mode,
                "image_resolution": self.image_resolution,
            },
            point_frame_ids=point_frame_ids,
        )


# ---------------------------------------------------------------------------
# DUSt3R Runner (Naver Labs)
# ---------------------------------------------------------------------------
class DUSt3RRunner(BaseRunner):
    """
    Adapter für NAVER/DUSt3R.
    Erwartet dust3r als installierte Bibliothek oder im PYTHONPATH.
    """
    method_name = "dust3r"

    def __init__(
        self,
        device: Optional[str] = None,
        model_name: str = "NAVER/DUSt3R_ViTLarge_BaseDecoder_512",
        schedule: str = "linear",
        n_iter: int = 300,
    ):
        super().__init__(device)
        from dust3r.model import AsymmetricCroCo3DStereo

        safe_globals = getattr(torch.serialization, "safe_globals", None)
        if safe_globals is not None and Path(model_name).is_file():
            from argparse import Namespace

            # The trusted local checkpoint stores Namespace metadata; keep the allowlist scoped to this load.
            with safe_globals([Namespace]):
                model = AsymmetricCroCo3DStereo.from_pretrained(model_name)
        else:
            model = AsymmetricCroCo3DStereo.from_pretrained(model_name)
        self.model = model.to(self.device)
        self.model.eval()
        self.schedule = schedule
        self.n_iter = n_iter

    def run(self, samples: List[FrameSample]) -> ReconstructionResult:
        from dust3r.inference import inference
        from dust3r.image_pairs import make_pairs
        from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
        from dust3r.utils.image import load_images

        image_paths = [str(s.image_path) for s in samples]
        images = load_images(image_paths, size=512)

        t0 = self._time_block()
        pairs = make_pairs(images, scene_graph="complete")
        output = inference(pairs, self.model, self.device, batch_size=1)

        # Globales Alignment / Punktwolken-Optimierung
        scene = global_aligner(
            output,
            device=self.device,
            mode=GlobalAlignerMode.PointCloudOptimizer,
        )
        loss = scene.compute_global_alignment(
            init="mst", niter=self.n_iter, schedule=self.schedule
        )
        dt = self._elapsed(t0)

        # Extraktion von Punktwolke und Kamera-Posen
        pts3d = scene.get_pts3d()
        if isinstance(pts3d, list):
            pts3d = torch.cat([p.view(-1, 3) for p in pts3d], dim=0)
        point_cloud = pts3d.detach().cpu().numpy()

        poses = scene.get_im_poses().detach().cpu().numpy()
        poses = normalize_camera_poses(poses, input_convention="camera_to_world")

        return ReconstructionResult(
            method=self.method_name,
            frame_ids=[s.frame_id for s in samples],
            camera_poses=poses,
            point_cloud=point_cloud,
            confidence=None,
            inference_time_s=dt,
            device=self.device,
            num_frames=len(samples),
            extra={"final_loss": float(loss) if isinstance(loss, (int, float, np.number)) else 0.0},
        )


# ---------------------------------------------------------------------------
# MASt3R Runner (Naver Labs)
# ---------------------------------------------------------------------------
class MASt3RRunner(BaseRunner):
    """
    Adapter für NAVER/MASt3R (Matching & 3D Reconstruction).
    Erwartet mast3r als installierte Bibliothek oder im PYTHONPATH.
    """
    method_name = "mast3r"

    def __init__(
        self,
        device: Optional[str] = None,
        model_name: Optional[str] = None,
        n_iter: int = 200,
    ):
        super().__init__(device)
        mast3r_repo = Path(__file__).resolve().parents[1] / "repos" / "mast3r"
        if not mast3r_repo.is_dir():
            raise ImportError(f"[MASt3RRunner] Local MASt3R source not found: {mast3r_repo}")
        if str(mast3r_repo) not in sys.path:
            sys.path.insert(0, str(mast3r_repo))

        checkpoint = Path(model_name) if model_name is not None else (
            mast3r_repo.parents[1]
            / "checkpoints"
            / "mast3r"
            / "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"[MASt3RRunner] Local checkpoint not found: {checkpoint}"
            )

        from mast3r.model import AsymmetricMASt3R

        self.model = AsymmetricMASt3R.from_pretrained(str(checkpoint)).to(self.device)
        self.model.eval()
        self.n_iter = n_iter

    def run(self, samples: List[FrameSample]) -> ReconstructionResult:
        from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
        from mast3r.image_pairs import make_pairs
        from dust3r.utils.image import load_images
        from tempfile import TemporaryDirectory

        image_paths = [str(s.image_path) for s in samples]
        images = load_images(image_paths, size=512)
        pairs = make_pairs(images, scene_graph="complete")

        t0 = self._time_block()
        with TemporaryDirectory(prefix="mast3r-cache-") as cache_dir:
            scene = sparse_global_alignment(
                image_paths,
                pairs,
                cache_dir,
                self.model,
                device=self.device,
                niter1=self.n_iter,
                niter2=self.n_iter,
            )
            poses = scene.get_im_poses().detach().cpu().numpy()
            poses = normalize_camera_poses(
                poses,
                input_convention="camera_to_world",
            )
            pts3d = scene.get_sparse_pts3d()
            if isinstance(pts3d, list):
                pts3d = torch.cat([points.reshape(-1, 3) for points in pts3d], dim=0)
            point_cloud = pts3d.detach().cpu().numpy()
        dt = self._elapsed(t0)

        return ReconstructionResult(
            method=self.method_name,
            frame_ids=[s.frame_id for s in samples],
            camera_poses=poses,
            point_cloud=point_cloud,
            confidence=None,
            inference_time_s=dt,
            device=self.device,
            num_frames=len(samples),
            extra={},
        )