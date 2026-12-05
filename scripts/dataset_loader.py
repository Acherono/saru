import csv
import json
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple, Union

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


@dataclass(frozen=True)
class PositionGT:
    frame_id: int
    position: Optional[np.ndarray]
    status: str
    reason: Optional[str] = None
    source: Optional[str] = None


@dataclass(frozen=True)
class OrientationGT:
    frame_id: int
    omega_deg: Optional[float]
    phi_deg: Optional[float]
    kappa_deg: Optional[float]
    status: str = "UNAVAILABLE"
    reason: str = "Euler convention and camera reference frame are unresolved"


@dataclass(frozen=True)
class TimestampMetadata:
    frame_id: int
    value: Optional[float]
    status: str
    reason: Optional[str] = None


@dataclass(frozen=True)
class CalibrationMetadata:
    intrinsics: Optional[np.ndarray]
    distortion_coefficients: Optional[np.ndarray]
    width: Optional[int]
    height: Optional[int]
    source: Optional[str]
    status: str
    reason: Optional[str] = None
    original_intrinsics: Optional[np.ndarray] = None
    effective_intrinsics: Optional[np.ndarray] = None
    original_width: Optional[int] = None
    original_height: Optional[int] = None
    effective_width: Optional[int] = None
    effective_height: Optional[int] = None
    scale_x: Optional[float] = None
    scale_y: Optional[float] = None
    transformation: str = "NONE"


@dataclass
class FrameSample:
    """Einheitliches Datenformat für einzelne Kamera-Frames aller Datensätze."""
    frame_id: int
    image_path: Path
    image: Optional[np.ndarray] = None       # RGB-Bild (H, W, 3) als uint8
    timestamp: Optional[float] = None        # Zeitstempel in Sekunden
    timestamp_available: bool = False        # True only for verified source timestamps
    intrinsics: Optional[np.ndarray] = None   # Kamera-Matrix K (3, 3)
    pose_gt: Optional[np.ndarray] = None      # Only set when full GT pose orientation is verified
    position_gt: Optional[np.ndarray] = None  # Verified camera-center GT position (3,)
    position_gt_valid: bool = False
    orientation_gt_raw: Optional[Dict[str, float]] = None  # Unconverted source Euler fields
    orientation_gt_valid: bool = False
    position_gt_status: str = "UNAVAILABLE"
    position_gt_reason: Optional[str] = None
    timestamp_status: str = "UNAVAILABLE"
    timestamp_reason: Optional[str] = None
    timestamp_record_order: Optional[list[int]] = None
    timestamp_duplicate_ids: Optional[list[int]] = None
    timestamp_regression_rows: Optional[list[Dict[str, Any]]] = None
    calibration: Optional[CalibrationMetadata] = None
    calibration_available: bool = False
    calibration_status: str = "UNAVAILABLE"
    calibration_reason: Optional[str] = None
    original_image_width: Optional[int] = None
    original_image_height: Optional[int] = None
    effective_image_width: Optional[int] = None
    effective_image_height: Optional[int] = None
    orientation_gt_status: str = "UNAVAILABLE"
    orientation_gt_reason: str = "Euler convention and camera reference frame are unresolved"
    annotations: Optional[Dict[str, Any]] = None  # Bounding Boxes / Metadaten (AU-AIR)


class BaseDatasetLoader:
    def __init__(self, data_dir: Union[str, Path]):
        self.data_dir = Path(data_dir)

    def _get_sorted_frame_paths(self, sub_dir: str = "frames") -> List[Path]:
        """Sammelt Bilddateien explizit aus dem Zielordner (z.B. frames/) statt global im Root."""
        search_root = self.data_dir / sub_dir if (self.data_dir / sub_dir).exists() else self.data_dir
        extensions = ('*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG')
        paths = []
        for ext in extensions:
            paths.extend(search_root.rglob(ext))

        unique_paths = sorted(list(set(paths)), key=lambda p: p.name)
        return unique_paths

    def load_image(self, image_path: Path, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """Liest ein Bild ein, konvertiert zu RGB und skaliert es optional."""
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Bild konnte nicht geladen werden: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if target_size:
            img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
        return img


class ZurichMAVLoader(BaseDatasetLoader):
    """Loader für den Zurich MAV-Datensatz mit stabiler imgid/Frame-ID-Zuordnung."""

    def __init__(self, data_dir: Union[str, Path] = "data/zurich_mav"):
        super().__init__(data_dir)
        self._position_duplicate_ids_by_imgid: set[int] = set()
        self._position_duplicate_conflicts_by_imgid: set[int] = set()
        self._timestamp_duplicate_ids_by_imgid: set[int] = set()
        self._timestamp_duplicate_conflicts_by_imgid: set[int] = set()
        self._timestamp_record_order_by_imgid: Dict[int, list[int]] = {}
        self._timestamp_regressions: list[Dict[str, Any]] = []
        self._calibration = self._load_calibration()
        self._intrinsics = self._calibration.intrinsics
        (
            self._gt_position_by_imgid,
            self._gt_position_status_by_imgid,
            self._gt_orientation_raw_by_imgid,
            self._gt_timestamp_by_imgid,
            self._timestamp_status_by_imgid,
            self._timestamp_reason_by_imgid,
        ) = self._load_ground_truth()
        self.position_duplicate_ids = list(sorted(self._position_duplicate_ids_by_imgid))
        self.position_duplicate_conflicts = list(sorted(self._position_duplicate_conflicts_by_imgid))
        self.timestamp_duplicate_ids = list(sorted(self._timestamp_duplicate_ids_by_imgid))
        self.timestamp_duplicate_conflicts = list(sorted(self._timestamp_duplicate_conflicts_by_imgid))
        self.timestamp_regressions = list(self._timestamp_regressions)

    @staticmethod
    def _extract_frame_id(path: Path) -> Optional[int]:
        stem = path.stem
        digits = ''.join(ch for ch in stem if ch.isdigit())
        if not digits:
            return None
        return int(digits)

    def _load_calibration(self) -> CalibrationMetadata:
        calib_candidates = [
            self.data_dir / "calibration" / "calibration_data.npz",
            *list(self.data_dir.rglob("calibration_data.npz")),
            *list(self.data_dir.rglob("calib.txt")),
        ]
        for calib_path in dict.fromkeys(calib_candidates):
            try:
                if calib_path.suffix == ".npz":
                    with np.load(calib_path, allow_pickle=False) as data:
                        K = None
                        for key in ("intrinsic_matrix", "K"):
                            if key in data:
                                candidate = np.asarray(data[key], dtype=np.float64)
                                if candidate.shape == (3, 3):
                                    K = np.array(candidate, copy=True)
                                    break
                        distortion = np.asarray(data["distCoeff"], dtype=np.float64).copy() if "distCoeff" in data else None
                        if K is not None:
                            dimensions = []
                            calib_images = self.data_dir / "frames" / "MAV Images Calib"
                            if calib_images.exists():
                                for image_path in sorted(calib_images.rglob("*")):
                                    if image_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                                        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
                                        if image is not None:
                                            dimensions.append((image.shape[1], image.shape[0]))
                            unique_dimensions = sorted(set(dimensions))
                            width = unique_dimensions[0][0] if len(unique_dimensions) == 1 else None
                            height = unique_dimensions[0][1] if len(unique_dimensions) == 1 else None
                            if len(unique_dimensions) != 1:
                                status = "UNAVAILABLE" if not unique_dimensions else "INCOMPATIBLE"
                                reason = "Calibration image dimensions are missing or inconsistent." if not unique_dimensions else "Calibration images have inconsistent dimensions."
                            else:
                                status = "AVAILABLE"
                                reason = None
                            return CalibrationMetadata(
                                intrinsics=K.copy() if K is not None else None,
                                distortion_coefficients=distortion,
                                width=width,
                                height=height,
                                source=str(calib_path),
                                status=status,
                                reason=reason,
                                original_intrinsics=K.copy() if K is not None else None,
                                effective_intrinsics=K.copy() if K is not None else None,
                                original_width=width,
                                original_height=height,
                                effective_width=width,
                                effective_height=height,
                                scale_x=1.0,
                                scale_y=1.0,
                                transformation="NONE",
                            )
                elif calib_path.name == "calib.txt":
                    data = np.loadtxt(calib_path)
                    if data.shape == (3, 3):
                        K = data.astype(np.float64)
                    elif data.size >= 4:
                        fx, fy, cx, cy = data.flatten()[:4]
                        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
                    else:
                        K = None
                    if K is not None:
                        return CalibrationMetadata(
                            intrinsics=K.copy(),
                            distortion_coefficients=None,
                            width=None,
                            height=None,
                            source=str(calib_path),
                            status="AVAILABLE",
                            reason=None,
                            original_intrinsics=K.copy(),
                            effective_intrinsics=K.copy(),
                            original_width=None,
                            original_height=None,
                            effective_width=None,
                            effective_height=None,
                            scale_x=1.0,
                            scale_y=1.0,
                            transformation="NONE",
                        )
            except Exception as exc:
                print(f"[ZurichMAVLoader] Warnung beim Lesen der Kalibrierung ({calib_path}): {exc}")
        return CalibrationMetadata(None, None, None, None, None, "UNAVAILABLE", "No usable calibration metadata found.")

    def _load_intrinsics(self) -> Optional[np.ndarray]:
        return self._calibration.intrinsics if hasattr(self, "_calibration") else None

    def _load_ground_truth(
        self,
    ) -> Tuple[
        Dict[int, np.ndarray],
        Dict[int, Dict[str, Optional[str]]],
        Dict[int, Dict[str, float]],
        Dict[int, float],
        Dict[int, str],
        Dict[int, str],
    ]:
        gt_path = self.data_dir / "ground_truth" / "GroundTruthAGL.csv"
        position_by_imgid: Dict[int, np.ndarray] = {}
        position_status_by_imgid: Dict[int, Dict[str, Optional[str]]] = {}
        orientation_raw_by_imgid: Dict[int, Dict[str, float]] = {}

        position_records: Dict[int, list[tuple[np.ndarray, Dict[str, float]]]] = {}
        if gt_path.exists():
            try:
                with open(gt_path, newline='', encoding='utf-8') as handle:
                    reader = csv.DictReader(handle)
                    for row in reader:
                        clean_row = {str(key).strip(): value for key, value in row.items() if key is not None}
                        if not clean_row.get("imgid"):
                            continue
                        try:
                            imgid = int(float(clean_row["imgid"]))
                            position = np.array([
                                float(clean_row["x_gt"]),
                                float(clean_row["y_gt"]),
                                float(clean_row["z_gt"]),
                            ], dtype=np.float64)
                            orientation = {
                                "omega_gt": float(clean_row["omega_gt"]),
                                "phi_gt": float(clean_row["phi_gt"]),
                                "kappa_gt": float(clean_row["kappa_gt"]),
                            }
                        except (KeyError, TypeError, ValueError, OverflowError):
                            continue
                        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(list(orientation.values()))):
                            position_status_by_imgid[imgid] = {
                                "status": "INVALID",
                                "reason": "AGL position or raw orientation record contains non-finite values.",
                            }
                            continue
                        position_records.setdefault(imgid, []).append((position, orientation))
                        orientation_raw_by_imgid.setdefault(imgid, orientation)
            except Exception as exc:
                print(f"[ZurichMAVLoader] Hinweis: AGL nicht geladen ({exc}).")

        for imgid, records in position_records.items():
            first_position = records[0][0]
            first_orientation = records[0][1]
            conflicting = any(
                not np.array_equal(first_position, record_position)
                or first_orientation != record_orientation
                for record_position, record_orientation in records[1:]
            )
            if len(records) > 1:
                self._position_duplicate_ids_by_imgid.add(imgid)
            if conflicting:
                self._position_duplicate_conflicts_by_imgid.add(imgid)
                position_status_by_imgid[imgid] = {
                    "status": "INVALID",
                    "reason": "Duplicate AGL imgid has conflicting position values.",
                }
                continue
            position_by_imgid[imgid] = first_position.copy()
            position_status_by_imgid[imgid] = {
                "status": "AVAILABLE",
                "reason": "Duplicate AGL imgid has identical position values." if len(records) > 1 else None,
            }

        timestamp_by_imgid: Dict[int, float] = {}
        timestamp_status_by_imgid: Dict[int, str] = {}
        timestamp_reason_by_imgid: Dict[int, str] = {}
        timestamp_records: Dict[int, list[tuple[float, int]]] = {}
        timestamp_path = self.data_dir / "ground_truth" / "GroundTruthAGM.csv"
        previous: Optional[tuple[int, float]] = None

        if timestamp_path.exists():
            try:
                with open(timestamp_path, newline='', encoding='utf-8') as handle:
                    reader = csv.DictReader(handle)
                    for row_number, row in enumerate(reader, start=2):
                        clean_row = {str(key).strip(): value for key, value in row.items() if key is not None}
                        if not clean_row.get("imgid"):
                            continue
                        try:
                            imgid = int(float(clean_row["imgid"]))
                            timestamp_raw = clean_row.get("Timpstemp") or clean_row.get("Timestemp")
                            if timestamp_raw is None:
                                continue
                            timestamp = float(timestamp_raw)
                        except (KeyError, TypeError, ValueError, OverflowError):
                            continue
                        if not np.isfinite(timestamp):
                            timestamp_status_by_imgid[imgid] = "INVALID"
                            timestamp_reason_by_imgid[imgid] = "AGM timestamp is non-finite."
                            continue

                        timestamp_records.setdefault(imgid, []).append((timestamp, row_number))
                        self._timestamp_record_order_by_imgid.setdefault(imgid, []).append(row_number)
                        if previous is not None:
                            previous_id, previous_timestamp = previous
                            if timestamp < previous_timestamp:
                                self._timestamp_regressions.append({
                                    "csv_row": row_number,
                                    "previous_imgid": previous_id,
                                    "imgid": imgid,
                                    "previous_timestamp": previous_timestamp,
                                    "timestamp": timestamp,
                                    "difference": timestamp - previous_timestamp,
                                })
                        previous = (imgid, timestamp)
            except Exception as exc:
                print(f"[ZurichMAVLoader] Hinweis: AGM nicht geladen ({exc}).")

        for imgid, records in timestamp_records.items():
            values = [value for value, _ in records]
            if len(records) > 1:
                self._timestamp_duplicate_ids_by_imgid.add(imgid)
            if any(value != values[0] for value in values[1:]):
                self._timestamp_duplicate_conflicts_by_imgid.add(imgid)
                timestamp_status_by_imgid[imgid] = "INVALID"
                timestamp_reason_by_imgid[imgid] = "Duplicate AGM imgid has conflicting timestamp values."
                continue
            timestamp_by_imgid[imgid] = values[0]
            timestamp_status_by_imgid[imgid] = "AVAILABLE"
            timestamp_reason_by_imgid[imgid] = (
                "Duplicate AGM imgid has identical timestamp values." if len(records) > 1 else None
            )

        return (
            position_by_imgid,
            position_status_by_imgid,
            orientation_raw_by_imgid,
            timestamp_by_imgid,
            timestamp_status_by_imgid,
            timestamp_reason_by_imgid,
        )

    def get_sequence(self, max_frames: Optional[int] = None, target_size: Optional[Tuple[int, int]] = None) -> List[FrameSample]:
        if target_size is not None:
            if (
                not isinstance(target_size, (tuple, list))
                or len(target_size) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) for value in target_size)
                or any(value <= 0 for value in target_size)
            ):
                raise ValueError("target_size must contain two positive integer dimensions (width, height).")

        frame_root = self.data_dir / "frames"
        mav_root = frame_root / "MAV Images" if (frame_root / "MAV Images").exists() else frame_root
        frame_paths = self._get_sorted_frame_paths(sub_dir="frames")

        if mav_root.exists():
            frame_paths = sorted(mav_root.rglob("*.jpg"), key=lambda p: self._extract_frame_id(p) or 0)
            frame_paths.extend(sorted(mav_root.rglob("*.png"), key=lambda p: self._extract_frame_id(p) or 0))
            frame_paths = sorted(set(frame_paths), key=lambda p: self._extract_frame_id(p) or 0)

        if max_frames:
            frame_paths = frame_paths[:max_frames]

        samples: List[FrameSample] = []
        for path in frame_paths:
            frame_id = self._extract_frame_id(path)
            if frame_id is None:
                continue

            if max_frames is not None and len(samples) >= max_frames:
                break

            timestamp_status = self._timestamp_status_by_imgid.get(frame_id, "UNAVAILABLE")
            timestamp_available = timestamp_status == "AVAILABLE"
            timestamp = self._gt_timestamp_by_imgid.get(frame_id) if timestamp_available else None
            position_status = self._gt_position_status_by_imgid.get(frame_id, {"status": "UNAVAILABLE", "reason": "No exact AGL imgid match."})
            position_available = position_status["status"] == "AVAILABLE"
            original_image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if original_image is None:
                raise FileNotFoundError(f"Unable to read Zurich MAV image: {path}")
            original_height, original_width = original_image.shape[:2]
            img = self.load_image(path, target_size=target_size)
            effective_height, effective_width = img.shape[:2]
            calibration_available = (
                self._calibration.status == "AVAILABLE"
                and original_width == self._calibration.width
                and original_height == self._calibration.height
                and original_width > 0
                and original_height > 0
                and effective_width > 0
                and effective_height > 0
            )
            if calibration_available:
                calibration_status = "AVAILABLE"
                calibration_reason = None
                sx = effective_width / original_width
                sy = effective_height / original_height
                affine = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                k_original = np.array(self._calibration.original_intrinsics, dtype=np.float64, copy=True)
                k_effective = affine @ k_original
                if effective_width == original_width and effective_height == original_height:
                    transformation = "NONE"
                elif sx != sy:
                    transformation = "ANISOTROPIC_RESIZE"
                else:
                    transformation = "DIRECT_RESIZE"
                frame_calibration = CalibrationMetadata(
                    intrinsics=k_effective,
                    distortion_coefficients=(
                        np.array(self._calibration.distortion_coefficients, dtype=np.float64, copy=True)
                        if self._calibration.distortion_coefficients is not None
                        else None
                    ),
                    width=effective_width,
                    height=effective_height,
                    source=self._calibration.source,
                    status="AVAILABLE",
                    reason=None,
                    original_intrinsics=k_original,
                    effective_intrinsics=k_effective,
                    original_width=original_width,
                    original_height=original_height,
                    effective_width=effective_width,
                    effective_height=effective_height,
                    scale_x=sx,
                    scale_y=sy,
                    transformation=transformation,
                )
            else:
                if self._calibration.status == "AVAILABLE":
                    calibration_status = "INCOMPATIBLE"
                    if original_width != self._calibration.width or original_height != self._calibration.height:
                        calibration_reason = f"Calibration image dimensions {self._calibration.width}x{self._calibration.height} do not match main image dimensions {original_width}x{original_height}."
                    else:
                        calibration_reason = "Effective image dimensions could not support calibration."
                else:
                    calibration_status = self._calibration.status
                    calibration_reason = self._calibration.reason
                frame_calibration = CalibrationMetadata(
                    intrinsics=None,
                    distortion_coefficients=(
                        np.array(self._calibration.distortion_coefficients, dtype=np.float64, copy=True)
                        if self._calibration.distortion_coefficients is not None
                        else None
                    ),
                    width=effective_width,
                    height=effective_height,
                    source=self._calibration.source,
                    status=calibration_status,
                    reason=calibration_reason,
                    original_intrinsics=(
                        np.array(self._calibration.original_intrinsics, dtype=np.float64, copy=True)
                        if self._calibration.original_intrinsics is not None
                        else None
                    ),
                    effective_intrinsics=None,
                    original_width=original_width,
                    original_height=original_height,
                    effective_width=effective_width,
                    effective_height=effective_height,
                    scale_x=None,
                    scale_y=None,
                    transformation="UNSUPPORTED_OR_INCOMPATIBLE",
                )
            sample = FrameSample(
                frame_id=frame_id,
                image_path=path,
                image=img,
                timestamp=timestamp,
                timestamp_available=timestamp_available,
                intrinsics=(frame_calibration.effective_intrinsics if frame_calibration.status == "AVAILABLE" else None),
                position_gt=self._gt_position_by_imgid.get(frame_id) if position_available else None,
                position_gt_valid=position_available,
                position_gt_status=position_status["status"],
                position_gt_reason=position_status["reason"] or ("No exact AGL imgid match." if position_status["status"] == "UNAVAILABLE" else None),
                timestamp_status=timestamp_status,
                timestamp_reason=(
                    self._timestamp_reason_by_imgid.get(frame_id)
                    if timestamp_status != "UNAVAILABLE"
                    else "No exact AGM imgid match."
                ),
                timestamp_record_order=list(self._timestamp_record_order_by_imgid.get(frame_id, [])),
                timestamp_duplicate_ids=sorted(self.timestamp_duplicate_ids),
                timestamp_regression_rows=list(self.timestamp_regressions),
                calibration=frame_calibration,
                calibration_available=calibration_available,
                calibration_status=calibration_status,
                calibration_reason=calibration_reason,
                original_image_width=original_width,
                original_image_height=original_height,
                effective_image_width=effective_width,
                effective_image_height=effective_height,
                orientation_gt_status="UNAVAILABLE",
                orientation_gt_reason="Euler convention and camera reference frame are unresolved",
                orientation_gt_raw=self._orientation_gt_raw_by_imgid.get(frame_id) if hasattr(self, "_orientation_gt_raw_by_imgid") else self._gt_orientation_raw_by_imgid.get(frame_id),
                orientation_gt_valid=False,
            )
            samples.append(sample)
        return samples


class AUAIRLoader(BaseDatasetLoader):
    """Loader für den AU-AIR Drohnen-Datensatz mit geprüftem Annotations-Parsing."""

    def __init__(self, data_dir: Union[str, Path] = "data/auair"):
        super().__init__(data_dir)
        self._annotations = self._load_annotations()

    def _load_annotations(self) -> Dict[str, Any]:
        ann_files = list(self.data_dir.rglob("annotations.json"))
        if not ann_files:
            return {}
        
        try:
            with open(ann_files[0], 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            # Sanity Check & Normalisierung: AU-AIR speichert Bounding-Boxes in "annotations" Liste
            ann_map = {}
            if isinstance(data, dict) and "annotations" in data:
                for item in data["annotations"]:
                    img_name = item.get("image_name")
                    if img_name:
                        ann_map[img_name] = item
                return ann_map
            elif isinstance(data, dict):
                return data
        except Exception as e:
            print(f"[AUAIRLoader] Fehler beim Laden der Annotationen: {e}")
        return {}

    def get_sequence(self, max_frames: Optional[int] = None, target_size: Optional[Tuple[int, int]] = None) -> List[FrameSample]:
        frame_paths = self._get_sorted_frame_paths(sub_dir="frames")
        if max_frames:
            frame_paths = frame_paths[:max_frames]

        samples = []
        for idx, path in enumerate(frame_paths):
            img = self.load_image(path, target_size=target_size)
            ann = self._annotations.get(path.name, None)

            sample = FrameSample(
                frame_id=idx,
                image_path=path,
                image=img,
                annotations=ann
            )
            samples.append(sample)
        return samples


if __name__ == "__main__":
    print("=== Teste aktualisierte Daten-Pipeline ===")
    
    zm_loader = ZurichMAVLoader("data/zurich_mav")
    zm_samples = zm_loader.get_sequence(max_frames=3, target_size=(384, 288))
    print(f"[Zurich MAV] Samples: {len(zm_samples)}")
    if zm_samples:
        s = zm_samples[0]
        print(f" -> Frame 0: {s.image_path.name} | Position GT valid: {s.position_gt_valid} | Orientation GT valid: {s.orientation_gt_valid}")

    au_loader = AUAIRLoader("data/auair")
    au_samples = au_loader.get_sequence(max_frames=3, target_size=(384, 288))
    print(f"[AU-AIR] Samples: {len(au_samples)}")
    if au_samples:
        s = au_samples[0]
        has_ann = sum(1 for x in au_samples if x.annotations is not None)
        print(f" -> Frame 0: {s.image_path.name} | Annotationen gematcht: {has_ann}/{len(au_samples)}")