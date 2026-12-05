"""
Zentraler Einstiegspunkt (CLI) fuer die 3D-Rekonstruktions- und Evaluierungs-Pipeline.

Verfuegbare Subcommands:
  - inspect:   Prueft Daten, Frames, Ground-Truth-Posen und Annotationen eines Datensatzes.
  - infer:     Fuehrt ein einzelnes Modell auf einer Bildsequenz aus und speichert .npz / .json.
  - benchmark: Orchestriert Benchmarks ueber mehrere Datensaetze und Modelle mit Metrik-Report.
  - visualize: Startet den interaktiven 3D-Viser-Webserver zur Inspektion von Punktwolken & Trajektorien.
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

# Fuege das scripts/-Verzeichnis zum Systempfad hinzu
SCRIPTS_DIR = Path(__file__).parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dataset_loader import ZurichMAVLoader, AUAIRLoader
from inference import (
    VGGTOmegaRunner,
    DUSt3RRunner,
    MASt3RRunner,
    VGGTRunner,
)
from benchmark import (
    run_single_benchmark,
    generate_markdown_table,
    LOADER_REGISTRY,
    RUNNER_REGISTRY,
)
from visualize import visualize as run_visualize


# ---------------------------------------------------------------------------
# Handler fuer Subcommands
# ---------------------------------------------------------------------------

def handle_inspect(args: argparse.Namespace) -> None:
    """Handler fuer 'main.py inspect'."""
    data_dir = Path(args.data_dir) if args.data_dir else Path(f"data/{args.dataset}")
    print(f"\n[Inspect] Pruefe Datensatz '{args.dataset}' in: {data_dir.resolve()}")

    if args.dataset not in LOADER_REGISTRY:
        print(f"Fehler: Unbekannter Datensatz '{args.dataset}'. Verfuegbar: {list(LOADER_REGISTRY.keys())}")
        return

    loader = LOADER_REGISTRY[args.dataset](data_dir=data_dir)
    samples = loader.get_sequence(max_frames=args.max_frames)

    print(f" -> Gefundene Sample-Frames: {len(samples)}")
    if not samples:
        print(" -> Keine Frames gefunden. Bitte Pfad oder Ordnerstruktur pruefen.")
        return

    position_gt_count = sum(1 for s in samples if s.position_gt_valid)
    orientation_gt_count = sum(1 for s in samples if s.orientation_gt_valid and s.pose_gt is not None)
    ann_count = sum(1 for s in samples if s.annotations is not None)

    print(f" -> GT-Kamerapositionen vorhanden: {position_gt_count}/{len(samples)}")
    print(f" -> Verifizierte GT-Orientierungen vorhanden: {orientation_gt_count}/{len(samples)}")
    print(f" -> Annotationen gematcht: {ann_count}/{len(samples)}")

    s0 = samples[0]
    print(f"\nSample 0 Details:")
    print(f" - Datei: {s0.image_path.name}")
    print(f" - Bild-Shape: {s0.image.shape if s0.image is not None else 'Nicht geladen'}")
    print(f" - Timestamp: {s0.timestamp}")
    print(f" - Intrinsics vorhanden: {s0.intrinsics is not None}")


def handle_infer(args: argparse.Namespace) -> None:
    """Handler fuer 'main.py infer'."""
    data_dir = Path(args.data_dir) if args.data_dir else Path(f"data/{args.dataset}")
    out_dir = Path(args.out_dir)

    print(f"\n[Infer] Fuehre Modell '{args.model}' auf Datensatz '{args.dataset}' aus...")
    record = run_single_benchmark(
        dataset_name=args.dataset,
        runner_name=args.model,
        data_dir=data_dir,
        out_dir=out_dir,
        max_frames=args.max_frames,
        device=args.device,
    )

    if record["status"] in {"SUCCESS", "PARTIAL"}:
        result_dir = Path(record["output_dir"])
        result_file = result_dir / f"{args.model}_result.npz"
        print(f"\n✅ Inferenz abgeschlossen! Ergebnis gespeichert unter:\n   {result_file.resolve()}")
        print(f"Experiment-Manifest: {(result_dir / 'experiment_manifest.json').resolve()}")
    else:
        print(f"\n❌ Inferenz fehlgeschlagen: {record['error_msg']}")


def handle_benchmark(args: argparse.Namespace) -> None:
    """Handler fuer 'main.py benchmark'."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    print(f"\n==================================================")
    print(f" Starte Multi-Benchmark Pipeline")
    print(f" Datensaetze: {args.datasets}")
    print(f" Modelle:    {args.models}")
    print(f"==================================================")

    from experiment_manifest import create_unique_output_directory
    from evaluation_manifest import create_evaluation_manifest, select_evaluation_samples

    batch_dir, _ = create_unique_output_directory(out_dir, "aggregate", "benchmark")
    results = []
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
            results.append(record)

    # Markdown Report & JSON speichern
    md_table = generate_markdown_table(results)
    md_file = batch_dir / "benchmark_summary.md"
    md_file.write_text(md_table, encoding="utf-8")

    print("\n==================================================")
    print(" BENCHMARK REPORT SUMMARY")
    print("==================================================\n")
    print(md_table)
    print(f"\n[Report gespeichert unter: {md_file.resolve()}]")


def handle_visualize(args: argparse.Namespace) -> None:
    """Handler fuer 'main.py visualize'."""
    result_path = Path(args.result_path)
    run_visualize(
        result_path=result_path,
        port=args.port,
        max_points=args.max_points,
    )


# ---------------------------------------------------------------------------
# Main CLI Parser
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Zentrale CLI fuer die 3D-Rekonstruktions- und Evaluierungs-Pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Verfuegbare Unterbefehle")

    # --- Subcommand: inspect ---
    p_inspect = subparsers.add_parser("inspect", help="Prueft Frames und Metadaten eines Datensatzes.")
    p_inspect.add_argument("--dataset", type=str, required=True, choices=list(LOADER_REGISTRY.keys()), help="Name des Datensatzes.")
    p_inspect.add_argument("--data_dir", type=str, default=None, help="Optionaler abweichender Daten-Ordnerpfad.")
    p_inspect.add_argument("--max_frames", type=int, default=5, help="Anzahl zu pruefender Frames.")

    # --- Subcommand: infer ---
    p_infer = subparsers.add_parser("infer", help="Fuehrt ein Rekonstruktionsmodell auf einer Sequenz aus.")
    p_infer.add_argument("--dataset", type=str, required=True, choices=list(LOADER_REGISTRY.keys()), help="Name des Datensatzes.")
    p_infer.add_argument("--model", type=str, required=True, choices=list(RUNNER_REGISTRY.keys()), help="Name des Modells.")
    p_infer.add_argument("--data_dir", type=str, default=None, help="Optionaler abweichender Daten-Ordnerpfad.")
    p_infer.add_argument("--out_dir", type=str, default="outputs/infer", help="Zielverzeichnis fuer Ergebnisse.")
    p_infer.add_argument("--max_frames", type=int, default=10, help="Maximale Frame-Anzahl.")
    p_infer.add_argument("--device", type=str, default=None, help="Device (cuda, cpu, mps).")

    # --- Subcommand: benchmark ---
    p_bm = subparsers.add_parser("benchmark", help="Fuehrt automatisierte Benchmarks ueber mehrere Modelle/Daten aus.")
    p_bm.add_argument("--datasets", nargs="+", default=["zurich_mav"], choices=list(LOADER_REGISTRY.keys()), help="Liste der Datensaetze.")
    p_bm.add_argument("--models", nargs="+", default=["vggt_omega", "dust3r"], choices=list(RUNNER_REGISTRY.keys()), help="Liste der Modelle.")
    p_bm.add_argument("--data_root", type=str, default="data", help="Basisordner der Datensaetze.")
    p_bm.add_argument("--out_dir", type=str, default="outputs/benchmark", help="Zielverzeichnis fuer Reports.")
    p_bm.add_argument("--max_frames", type=int, default=10, help="Maximale Frame-Anzahl pro Durchlauf.")
    p_bm.add_argument("--device", type=str, default=None, help="Device (cuda, cpu, mps).")

    # --- Subcommand: visualize ---
    p_vis = subparsers.add_parser("visualize", help="Startet die interaktive Viser 3D-Visualisierung im Browser.")
    p_vis.add_argument("--result_path", type=str, required=True, help="Pfad zur .npz Inferenz-Datei.")
    p_vis.add_argument("--port", type=int, default=8080, help="Port fuer den Viser Webserver.")
    p_vis.add_argument("--max_points", type=int, default=200000, help="Subsampling-Limit fuer Punkte.")

    args = parser.parse_args()

    if args.subcommand == "inspect":
        handle_inspect(args)
    elif args.subcommand == "infer":
        handle_infer(args)
    elif args.subcommand == "benchmark":
        handle_benchmark(args)
    elif args.subcommand == "visualize":
        handle_visualize(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()