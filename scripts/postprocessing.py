"""
Post-Processing Utilities fuer 3D-Punktwolken und Trajektorien.

Enthaelt Verfahren zur Rauschunterdrueckung, Ausreisser-Bereinigung 
und Datenoptimierung.
"""

from __future__ import annotations
from typing import Tuple, Optional, Dict, Any
import numpy as np
from scipy.spatial import cKDTree


def statistical_outlier_removal(
    points: np.ndarray,
    k: int = 20,
    std_ratio: float = 2.0,
    attributes: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]], np.ndarray]:
    """
    Bereinigt eine 3D-Punktwolke mittels Statistical Outlier Removal (SOR).

    Fuer jeden Punkt wird der mittlere Abstand zu seinen k naechsten Nachbarn berechnet.
    Punkte, deren mittlerer Abstand den Schwellenwert (Mittelwert + std_ratio * StdDev)
    überschreiten, werden als Ausreisser klassifiziert und entfernt.

    Args:
        points: (N, 3) NumPy-Array der 3D-Punktkoordinaten.
        k: Anzahl der zu berücksichtigenden naechsten Nachbarn (Standard: 20).
        std_ratio: Multiplikator fuer die Standardabweichung (Standard: 2.0).
                   Kleinere Werte filtern aggressiver, groessere konservativer.
        attributes: Optionales Dictionary mit synchronen Arrays (z.B. {"confidence": conf, "colors": col}),
                    die analog gefiltert werden.

    Returns:
        filtered_points: (M, 3) Bereinigte Punktwolke.
        filtered_attributes: Analog gefiltertes Attribute-Dictionary (falls uebergeben).
        inlier_mask: (N,) Boolesches Array (True = Inlier, False = Outlier).
    """
    if points is None or len(points) == 0:
        return points, attributes, np.array([], dtype=bool)

    if len(points) <= k:
        inlier_mask = np.ones(len(points), dtype=bool)
        return points, attributes, inlier_mask

    # 1. Effizienter k-d Baum fuer N-dimensionale NNS Suche
    tree = cKDTree(points)

    # 2. Distanzen zu den k naechsten Nachbarn abfragen (k+1, da Index 0 der Punkt selbst ist)
    distances, _ = tree.query(points, k=k + 1)

    # Mittlerer Abstand zu den k Nachbarn (Selbstabstand in Spalte 0 ignorieren)
    mean_distances = np.mean(distances[:, 1:], axis=1)

    # 3. Globale Verteilungsstatistik
    global_mean = float(np.mean(mean_distances))
    global_std = float(np.std(mean_distances))

    # 4. Schwellenwert bestimmen & Inlier-Maske erzeugen
    thresh = global_mean + std_ratio * global_std
    inlier_mask = mean_distances <= thresh

    # 5. Punkte und synchrone Attribute filtern
    filtered_points = points[inlier_mask]

    filtered_attributes = None
    if attributes is not None:
        filtered_attributes = {}
        for key, arr in attributes.items():
            if arr is not None and len(arr) == len(points):
                filtered_attributes[key] = arr[inlier_mask]
            else:
                filtered_attributes[key] = arr

    return filtered_points, filtered_attributes, inlier_mask