"""
Interaktive 3D-Visualisierung von Rekonstruktionsergebnissen und Trajektorien mit Viser.

Ladet .npz Ergebnisse aus der Inferenz und stellt Punktwolken, Kamera-Frustums 
und Trajektorien interaktiv im Browser dar.
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from postprocessing import statistical_outlier_removal
import numpy as np
from scipy.spatial.transform import Rotation as R
import viser


def load_reconstruction(npz_path: Path) -> Dict[str, Any]:
    """Ladet die gespeicherten Rekonstruktionsdaten (.npz)."""
    if not npz_path.exists():
        raise FileNotFoundError(f"Ergebnisdatei nicht gefunden: {npz_path}")
    
    data = np.load(npz_path, allow_pickle=True)
    return {
        "point_cloud": data.get("point_cloud"),
        "confidence": data.get("confidence"),
        "camera_poses": data.get("camera_poses"),
        "frame_ids": data.get("frame_ids"),
    }


def pose_to_pq(pose: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Konvertiert eine 4x4 SE(3) Matrix in Position (3,) und Quaternion wxyz (4,).
    """
    R_mat = pose[:3, :3]
    t_vec = pose[:3, 3]
    quat_xyzw = R.from_matrix(R_mat).as_quat()
    # Viser erwartet Quaternionen im Format [w, x, y, z]
    quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])
    return t_vec, quat_wxyz


def visualize(
    result_path: Path,
    port: int = 8080,
    max_points: int = 200000,
) -> None:
    """
    Erstellt den Viser Webserver und rendert Punktwolken, Kameras und Trajektorien.
    """
    print(f"[Visualize] Starte Viser Webserver auf http://localhost:{port}")
    server = viser.ViserServer(port=port)

    gui_use_sor = server.gui.add_checkbox("SOR-Filter aktivieren", initial_value=False)
    gui_sor_k = server.gui.add_slider("SOR k-Nachbarn", min=5, max=50, step=1, initial_value=20)
    gui_sor_std = server.gui.add_slider("SOR Std-Ratio", min=0.5, max=4.0, step=0.1, initial_value=2.0)

    def update_point_cloud() -> None:
        current_pts = pts
        current_conf = conf

        # SOR Ausreisser-Bereinigung anwenden
        if gui_use_sor.value and current_pts is not None:
            attrs = {"confidence": current_conf} if current_conf is not None else None
            current_pts, filtered_attrs, _ = statistical_outlier_removal(
                points=current_pts,
                k=int(gui_sor_k.value),
                std_ratio=float(gui_sor_std.value),
                attributes=attrs,
            )
            if filtered_attrs and "confidence" in filtered_attrs:
                current_conf = filtered_attrs["confidence"]

    # 1. Daten laden
    rec_data = load_reconstruction(result_path)
    pts = rec_data["point_cloud"]
    conf = rec_data["confidence"]
    poses = rec_data["camera_poses"]

    if pts is None and poses is None:
        print("[Visualize] Fehler: Weder Punktwolke noch Kamera-Posen in der Datei vorhanden.")
        return

    # Subsampling bei sehr grossen Punktwolken fuer flüssiges Browser-Rendering
    if pts is not None and len(pts) > max_points:
        print(f"[Visualize] Subsampling der Punktwolke von {len(pts)} auf {max_points} Punkte.")
        indices = np.random.choice(len(pts), size=max_points, replace=False)
        pts = pts[indices]
        if conf is not None:
            conf = conf.reshape(-1)[indices]

    # 2. Viser GUI-Bedienelemente erstellen
    server.gui.configure_theme(brand_color=(0, 150, 255))
    
    gui_point_size = server.gui.add_slider("Punktgroesse", min=0.001, max=0.05, step=0.001, initial_value=0.01)
    gui_show_pcs = server.gui.add_checkbox("Punktwolke anzeigen", initial_value=True)
    gui_show_cameras = server.gui.add_checkbox("Kamera-Frustums anzeigen", initial_value=True)
    gui_show_traj = server.gui.add_checkbox("Trajektorie anzeigen", initial_value=True)
    gui_frustum_scale = server.gui.add_slider("Kamera-Skalierung", min=0.02, max=0.5, step=0.01, initial_value=0.1)

    has_conf = conf is not None and len(conf) == len(pts) if pts is not None else False
    if has_conf:
        min_c, max_c = float(np.min(conf)), float(np.max(conf))
        gui_conf_thresh = server.gui.add_slider(
            "Konfidenz-Schwellenwert",
            min=min_c,
            max=max_c,
            step=(max_c - min_c) / 100.0 if max_c > min_c else 0.01,
            initial_value=min_c,
        )
    else:
        gui_conf_thresh = None

    # Node-Handles fuer dynamische GUI-Updates
    pc_handle = None
    frustum_handles: List[Any] = []
    traj_handle = None

    # 3. Rendermethoden definieren
    def update_point_cloud() -> None:
        nonlocal pc_handle
        if not gui_show_pcs.value or pts is None or len(pts) == 0:
            if pc_handle is not None:
                pc_handle.remove()
                pc_handle = None
            return

        current_pts = pts
        # Konfidenz-Filterung falls vorhanden
        if has_conf and gui_conf_thresh is not None:
            mask = conf >= gui_conf_thresh.value
            current_pts = pts[mask]

        if len(current_pts) == 0:
            if pc_handle is not None:
                pc_handle.remove()
                pc_handle = None
            return

        # Farbgebung: Farbverlauf basierend auf Z-Hoehe
        z_vals = current_pts[:, 2]
        z_min, z_max = np.min(z_vals), np.max(z_vals)
        z_norm = (z_vals - z_min) / (z_max - z_min + 1e-6)
        
        colors = np.zeros((len(current_pts), 3), dtype=np.uint8)
        colors[:, 0] = (z_norm * 255).astype(np.uint8)          # Rot-Anteil
        colors[:, 1] = ((1 - z_norm) * 128).astype(np.uint8)    # Gruen-Anteil
        colors[:, 2] = ((1 - z_norm) * 255).astype(np.uint8)    # Blau-Anteil

        if pc_handle is not None:
            pc_handle.remove()

        pc_handle = server.scene.add_point_cloud(
            name="/reconstruction/point_cloud",
            points=current_pts,
            colors=colors,
            point_size=gui_point_size.value,
        )

    def update_cameras_and_trajectory() -> None:
        nonlocal frustum_handles, traj_handle
        
        # Alte Frustums entfernen
        for h in frustum_handles:
            h.remove()
        frustum_handles.clear()

        if traj_handle is not None:
            traj_handle.remove()
            traj_handle = None

        if poses is None or len(poses) == 0:
            return

        positions = []
        scale = gui_frustum_scale.value

        for i, pose in enumerate(poses):
            pos, wxyz = pose_to_pq(pose)
            positions.append(pos)

            if gui_show_cameras.value:
                f_handle = server.scene.add_camera_frustum(
                    name=f"/reconstruction/cameras/cam_{i}",
                    fov=np.pi / 3.0,
                    aspect=1.33,
                    scale=scale,
                    wxyz=wxyz,
                    position=pos,
                    color=(255, 120, 0),
                )
                frustum_handles.append(f_handle)

        # Trajektorie als Spline zeichnen
        if gui_show_traj.value and len(positions) > 1:
            positions_arr = np.array(positions)
            traj_handle = server.scene.add_spline_catmull_rom(
                name="/reconstruction/trajectory",
                positions=positions_arr,
                color=(0, 200, 255),
                line_width=3.0,
            )

    # 4. Initiales Rendering & Event-Listener registrieren
    update_point_cloud()
    update_cameras_and_trajectory()

    gui_point_size.on_update(lambda _: update_point_cloud())
    gui_show_pcs.on_update(lambda _: update_point_cloud())
    if gui_conf_thresh is not None:
        gui_conf_thresh.on_update(lambda _: update_point_cloud())

    gui_show_cameras.on_update(lambda _: update_cameras_and_trajectory())
    gui_show_traj.on_update(lambda _: update_cameras_and_trajectory())
    gui_frustum_scale.on_update(lambda _: update_cameras_and_trajectory())

    print(f"\n✅ 3D-Szene bereit unter: http://localhost:{port}")
    print("Druecke Strg+C im Terminal zum Beenden.")
    
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[Viser] Server beendet.")


def main():
    parser = argparse.ArgumentParser(description="3D-Visualisierung fuer Rekonstruktionsergebnisse mit Viser.")
    parser.add_argument(
        "--result_path",
        type=str,
        required=True,
        help="Pfad zur .npz Datei der Inferenz (z.B. outputs/benchmark/zurich_mav/vggt_omega_result.npz)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port fuer den Viser Webserver (Standard: 8080).",
    )
    parser.add_argument(
        "--max_points",
        type=int,
        default=200000,
        help="Maximale Anzahl darzustellender Punkte (Subsampling fuer flüssige Performance).",
    )

    args = parser.parse_args()
    visualize(
        result_path=Path(args.result_path),
        port=args.port,
        max_points=args.max_points,
    )


if __name__ == "__main__":
    main()