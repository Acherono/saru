# 3D Reconstruction & Drone Pose Benchmarking Pipeline

Ein modulares Python-Framework zur Evaluierung und visuellen Analyse von 3D-Rekonstruktions- und Pose-Estimation-Modellen (**DUSt3R**, **MASt3R**, **VGGT-Omega**) auf Drohnen- und MAV-Datensätzen (z. B. **Zurich MAV**, **AU-AIR**).

---

## 🛠️ Features

* **Einheitlicher Dataset-Loader:** Nahtloser Zugriff auf Zurich MAV & AU-AIR inklusive Nearest-Neighbor GT-Pose Matching.
* **Modell-Runner:** Standardisierte Adapter für Inferenz und Speicherformate (`.npz` / `.json`).
* **Trajektorien-Evaluierung:** Sim(3) Umeyama-Alignment zur Berechnung von **Absolute Trajectory Error (ATE)** und **Relative Pose Error (RPE)**.
* **Post-Processing:** Statistical Outlier Removal (SOR) zur Punktwolken-Bereinigung.
* **Interaktive 3D-Visualisierung:** Web-UI basierend auf **Viser** zur Inspektion von Punktwolken, Trajektorien und Kamera-Frustums im Browser.
* **Zentrale CLI:** Alle Schritte über ein einziges Skript (`main.py`) ausführbar.

---

## 📁 Projektstruktur

.
├── data/                   # Datensätze (z. B. zurich_mav/, auair/)
├── outputs/                # Inferenz- und Benchmark-Ergebnisse
├── scripts/
│   ├── dataset_loader.py   # Data Loader (Zurich MAV & AU-AIR)
│   ├── inference.py        # Modell-Adapter (DUSt3R, MASt3R, VGGT-Omega)
│   ├── metrics.py          # Umeyama Alignment, ATE & RPE
│   ├── postprocessing.py   # Statistical Outlier Removal (SOR)
│   ├── benchmark.py        # Automatisiertes Multi-Benchmark Skript
│   └── visualize.py        # Viser 3D Web-Visualisierung
├── main.py                 # Zentrale CLI Steuerdatei
└── requirements.txt        # Python Abhängigkeiten


---

## 🚀 Installation

```bash
# 1. Repository klonen & Umgebung erstellen
git clone <repository-url>
cd 3d-recon-benchmark
python -m venv venv
source venv/bin/activate  # Unter Windows: venv\Scripts\activate

# 2. Abhängigkeiten installieren
pip install -r requirements.txt
```

💻 Nutzung (CLI)
Das zentrale Skript main.py stellt 4 Unterbefehle bereit:

1. Datensatz prüfen (inspect)
Überprüft Bilder, Ground-Truth-Posen und Metadaten vor der Inferenz:

Bash
python main.py inspect --dataset zurich_mav --max_frames 10
2. Einzelne Inferenz durchführen (infer)
Startet die 3D-Rekonstruktion eines spezifischen Modells auf einem Datensatz:

Bash
python main.py infer --dataset zurich_mav --model vggt_omega --max_frames 15
3. Automatisierter Multi-Benchmark (benchmark)
Führt mehrere Modelle über verschiedene Datensätze aus und erstellt eine Auswertungstabelle:

Bash
python main.py benchmark --datasets zurich_mav auair --models vggt_omega dust3r mast3r --max_frames 20
Die Ergebnisse werden unter outputs/benchmark/benchmark_summary.md als Markdown-Tabelle und als JSON-Datei gespeichert.

4. Interaktive 3D-Visualisierung (visualize)
Öffnet einen lokalen Viser-Webserver zur Ansicht der Rekonstruktion und Trajektorien:

Bash
python main.py visualize --result_path outputs/infer/zurich_mav/vggt_omega_result.npz --port 8080
Rufe im Browser http://localhost:8080 auf, um die 3D-Szene zu betrachten.

## Lokaler DUSt3R-Smoke-Test

Der lokale DUSt3R-Pfad wurde mit Python 3.13.14 und CPU-Inferenz auf zwei Zurich-MAV-Frames getestet. Das Projekt zielt weiterhin auf Python 3.10+; das lokale DUSt3R-Repository deklariert keine `Requires-Python`-Untergrenze. Python 3.13 ist damit fuer diesen Pfad praktisch getestet, aber nicht als offizielle DUSt3R-Unterstuetzung ausgewiesen. GPU-Inferenz wurde nicht verifiziert.

Die Root-Abhaengigkeiten enthalten die fuer diesen Adapter benoetigten Zusatzpakete. DUSt3R muss lokal unter `repos/dust3r` vorhanden sein; der optionale Test fuegt diesen Quellpfad selbst hinzu. Das Checkpoint muss unter `checkpoints/dust3r/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth` liegen. Es wird kein Checkpoint heruntergeladen.

PowerShell:

```powershell
$env:RUN_DUST3R_SMOKE = "1"
pytest -q tests/test_dust3r_smoke.py
```

Der Test laedt das lokale Checkpoint und fuehrt CPU-Inferenz mit genau zwei Zurich-MAV-Frames sowie einem Global-Alignment-Iterationsschritt aus. Er ist absichtlich nicht Teil des normalen `pytest tests -q`-Laufs. Beim Laden wird `argparse.Namespace` nur waehrend dieses Modell-Ladevorgangs als PyTorch-Safe-Global erlaubt; das globale oder unsichere Laden ist nicht aktiviert.