"""Redraw every figure of the paper from the files in results/; computes no result.

The entry point from the raw inputs is run_all.sh, run from any directory:
    bash run_all.sh [PTB-XL folder]
It checks the prerequisites (PTB-XL files, Python, the libraries of requirements.txt, the HuBERT-ECG weights),
records the computation environment in results/environment.txt, moves the HuBERT-ECG embedding cache aside,
runs every compute step (manifests, embeddings, evaluations, analyses, block-map fits, the graphical-abstract
trace) and then runs this file.

paper.py alone redraws the figures from results/ without PTB-XL, run from this directory:
    python paper.py
    python paper.py --out-dir <folder>   (journal files and manuscript PNGs into <folder>, e.g. for a check)

Figures: results/forest_auroc.png (preview); the two manuscript figures in ../manuscript/figures/ and the journal
EPS/TIFF files in ../admin/submission-r2/figures/; the graphical abstract in the same folder.
"""
import subprocess
import sys

STEPS = [
    ("forest plot", ["-m", "experiments.plot_forest"]),
    ("journal figures (manuscript PNGs + EPS/TIFF)", ["-m", "experiments.export_journal_figures"]),
    ("graphical abstract", ["-m", "experiments.graphical_abstract"]),
]


def main():
    import argparse
    import os
    from pathlib import Path
    ap = argparse.ArgumentParser(description="Redraw every figure of the paper from results/.")
    ap.add_argument("--out-dir", default=None,
                    help="write the journal files into this folder and the manuscript PNGs into its manuscript/ "
                         "subfolder instead of ../admin/submission-r2/figures/ and ../manuscript/figures/ "
                         "(sets BTTR_FIGURES_DIR and BTTR_MANUSCRIPT_FIGURES_DIR for the steps)")
    a = ap.parse_args()
    env = None
    if a.out_dir:
        out = Path(a.out_dir).resolve()
        (out / "manuscript").mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "BTTR_FIGURES_DIR": str(out), "BTTR_MANUSCRIPT_FIGURES_DIR": str(out / "manuscript")}
    for label, args in STEPS:
        print(f"\n== {label} ==", flush=True)
        subprocess.run([sys.executable, "-u", *args], check=True, env=env)
    where = a.out_dir or "results/forest_auroc.png and the manuscript and journal figure folders"
    print(f"\nDONE -> the forest preview, the manuscript and the journal figures in {where}.")


if __name__ == "__main__":
    main()
