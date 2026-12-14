#!/usr/bin/env bash
# Rebuild every result, table and figure of the paper from the raw PTB-XL inputs.
#
# Usage, from any directory:
#   bash run_all.sh [--check-only | --dry-run] [PTB-XL folder]
#
# PTB-XL folder: the folder holding ptbxl_database.csv, scp_statements.csv, records100/ and records500/;
# default $HOME/data/ptb-xl. A relative path is taken from the folder the command is run in. It is passed to
# the code as the environment variable PTBXL_DIR (core/config.py).
#
# 1. Checks every prerequisite (the PTB-XL files, python3, each library of requirements.txt, the weights of
#    every HuBERT-ECG checkpoint of HUBERT_CHECKPOINTS at the revision experiments/hubert_probe.py pins in
#    CHECKPOINT_REVISIONS) and, when one is missing, names each missing one with how to obtain it and exits 1
#    before any work.
# 2. Writes results/environment.txt (date, OS, machine, Python, library versions, torch device).
#    --check-only stops here and prints CHECK PASS.
# 3. Moves every cache a compute step would reuse (results/hubert_emb*.npz) aside into a dated folder
#    under <PTB-XL folder>/_run_all_aside/<date-time>/, so every result is recomputed from the raw inputs.
#    --dry-run lists those caches and the steps, then stops without moving or running anything.
# 4. Runs every compute step with python3 -u -m experiments.<name>, stopping at the first that fails.
# 5. Runs python3 -u paper.py, which redraws the figures from results/.
#
# Everything is written inside the code/ folder this script stands in (results/, manifests/), so a copy of
# code/ writes into the copy; export_journal_figures and graphical_abstract also write the figure files into
# ../manuscript/figures/ and ../admin/submission-r2/figures/ (see README.md).
set -euo pipefail

USAGE="usage: bash run_all.sh [--check-only | --dry-run] [PTB-XL folder]"
MODE=run
DATA_ARG=""
for arg in "$@"; do
    case "$arg" in
        --check-only) MODE=check ;;
        --dry-run) MODE=dry ;;
        -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
        -*) echo "unknown option: $arg ($USAGE)" >&2; exit 2 ;;
        *)
            if [ -n "$DATA_ARG" ]; then
                echo "more than one PTB-XL folder given ($USAGE)" >&2; exit 2
            fi
            DATA_ARG="$arg" ;;
    esac
done
PTBXL_DIR="${DATA_ARG:-$HOME/data/ptb-xl}"
case "$PTBXL_DIR" in
    /*) ;;
    *) PTBXL_DIR="$PWD/$PTBXL_DIR" ;;   # relative to the caller's folder, resolved before the cd below
esac
export PTBXL_DIR

# The HuBERT-ECG checkpoints whose frozen probes are scored. The first is the default of
# experiments/hubert_probe.py (DEFAULT_CHECKPOINT), scored by the steps without --checkpoint; each other
# one gets its own probe steps with --checkpoint after them. The weights check covers every one.
HUBERT_CHECKPOINTS=(Edoardo-Coppola/hubert-ecg-small Edoardo-Coppola/hubert-ecg-base Edoardo-Coppola/hubert-ecg-large)

CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$CODE_DIR"

# ------------------------------------------------------------------ 1. prerequisites
echo "== prerequisite check =="
missing=0
GET_DATA="download PTB-XL 1.0.3 into $PTBXL_DIR: aws s3 sync --no-sign-request s3://physionet-open/ptb-xl/ '$PTBXL_DIR/' (or the zip from https://physionet.org/content/ptb-xl/1.0.3/); see README.md, Data"

echo "PTB-XL folder: $PTBXL_DIR"
for f in ptbxl_database.csv scp_statements.csv; do
    if [ -f "$PTBXL_DIR/$f" ]; then
        echo "  ok       $f"
    else
        echo "  MISSING  $f in $PTBXL_DIR ($GET_DATA)"
        missing=1
    fi
done
for d in records100 records500; do
    if [ -d "$PTBXL_DIR/$d" ]; then
        echo "  ok       $d/"
    else
        echo "  MISSING  $d/ in $PTBXL_DIR ($GET_DATA)"
        missing=1
    fi
done

if command -v python3 >/dev/null 2>&1; then
    echo "  ok       python3 ($(command -v python3), $(python3 --version 2>&1))"
    # Each library of requirements.txt, by its import name.
    if ! python3 - "$CODE_DIR/requirements.txt" <<'PY'
import importlib, re, sys
IMPORT_NAME = {"scikit-learn": "sklearn", "PyWavelets": "pywt", "Pillow": "PIL"}
bad = 0
for line in open(sys.argv[1]):
    line = line.split("#", 1)[0].strip()
    if not line:
        continue
    dist = re.split(r"[<>=!~;\[ ]", line, maxsplit=1)[0]
    mod = IMPORT_NAME.get(dist, dist)
    try:
        importlib.import_module(mod)
        print(f"  ok       {dist} (import {mod})")
    except Exception as e:
        print(f"  MISSING  {dist} (import {mod} failed: {type(e).__name__}: {e}); install with: pip install -r requirements.txt")
        bad = 1
sys.exit(bad)
PY
    then
        missing=1
    fi
    # The HuBERT-ECG weights of every checkpoint of HUBERT_CHECKPOINTS, each at the revision pinned in
    # CHECKPOINT_REVISIONS of experiments/hubert_probe.py.
    if ! python3 - "$CODE_DIR/experiments/hubert_probe.py" "${HUBERT_CHECKPOINTS[@]}" <<'PY'
import ast, sys
src = open(sys.argv[1]).read()
wanted = sys.argv[2:]
names = {}
for node in ast.parse(src).body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        if node.targets[0].id in ("DEFAULT_CHECKPOINT", "CHECKPOINT_REVISIONS"):
            names[node.targets[0].id] = ast.literal_eval(node.value)
if set(names) != {"DEFAULT_CHECKPOINT", "CHECKPOINT_REVISIONS"}:
    print("  MISSING  DEFAULT_CHECKPOINT or CHECKPOINT_REVISIONS in experiments/hubert_probe.py; the HuBERT-ECG checkpoints and their pinned revisions cannot be read")
    sys.exit(1)
bad = 0
if not wanted or wanted[0] != names["DEFAULT_CHECKPOINT"]:
    print(f"  MISSING  the first checkpoint of HUBERT_CHECKPOINTS in run_all.sh ({wanted[0] if wanted else 'none'}) is not DEFAULT_CHECKPOINT of experiments/hubert_probe.py ({names['DEFAULT_CHECKPOINT']})")
    bad = 1
try:
    from huggingface_hub import HfApi, hf_hub_download
except Exception as e:
    print(f"  MISSING  HuBERT-ECG weights: huggingface_hub cannot be imported ({e}); install with: pip install -r requirements.txt")
    sys.exit(1)
files = ("config.json", "model.safetensors")
for repo in wanted:
    rev = names["CHECKPOINT_REVISIONS"].get(repo)
    if not rev:
        print(f"  MISSING  pinned revision of {repo} in CHECKPOINT_REVISIONS of experiments/hubert_probe.py")
        bad = 1
        continue
    what = f"HuBERT-ECG weights {repo}@{rev[:12]} ({', '.join(files)})"
    how = (f"connect to the network, with HF_HUB_OFFLINE unset, so that the hubert_probe step downloads them, or fetch them first (also with HF_HUB_OFFLINE unset) with: "
           f"python3 -c \"from huggingface_hub import hf_hub_download as d; [d('{repo}', f, revision='{rev}') for f in {files!r}]\"")
    try:
        for f in files:
            hf_hub_download(repo, f, revision=rev, local_files_only=True)
        print(f"  ok       {what} in the local Hugging Face cache")
        continue
    except Exception:
        pass
    try:
        info = HfApi().model_info(repo, revision=rev, timeout=20)
        have = {s.rfilename for s in (info.siblings or [])}
        lack = [f for f in files if f not in have]
        if lack:
            print(f"  MISSING  {what}: {', '.join(lack)} not in the repository at that revision")
            bad = 1
            continue
        print(f"  ok       {what} downloadable (not in the local cache; the hubert_probe step downloads them)")
    except Exception as e:
        print(f"  MISSING  {what}: not in the local Hugging Face cache and not reachable ({type(e).__name__}); {how}")
        bad = 1
sys.exit(bad)
PY
    then
        missing=1
    fi
else
    echo "  MISSING  python3 (not on PATH); install Python 3, then: pip install -r requirements.txt"
    echo "  MISSING  the HuBERT-ECG weights cannot be checked without python3"
    echo "  MISSING  the libraries of requirements.txt cannot be checked without python3"
    missing=1
fi

if [ "$missing" -ne 0 ]; then
    echo "CHECK FAIL: the prerequisites marked MISSING above are needed; nothing was run." >&2
    exit 1
fi

# ------------------------------------------------------------------ 2. environment record
if [ "$MODE" = dry ]; then
    echo "would write $CODE_DIR/results/environment.txt (a dry run leaves the record of the last run in place)"
else
mkdir -p "$CODE_DIR/results"
python3 - "$CODE_DIR/requirements.txt" "$CODE_DIR/results/environment.txt" <<'PY'
import datetime, platform, re, sys
from importlib import metadata
req, out = sys.argv[1], sys.argv[2]
lines = [
    "# Computation environment of the run; written by: bash run_all.sh (code/run_all.sh)",
    f"date: {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}",
]
if platform.system() == "Darwin":
    lines.append(f"os: macOS {platform.mac_ver()[0]} (Darwin {platform.release()})")
else:
    lines.append(f"os: {platform.system()} {platform.release()} ({platform.version()})")
lines += [
    f"machine: {platform.machine()}, {platform.processor() or 'processor unknown'}",
    f"python: {platform.python_version()} ({sys.executable})",
]
for line in open(req):
    line = line.split("#", 1)[0].strip()
    if not line:
        continue
    dist = re.split(r"[<>=!~;\[ ]", line, maxsplit=1)[0]
    lines.append(f"{dist}: {metadata.version(dist)} (requirement {line})")
import torch
cuda = torch.cuda.is_available()
mps = torch.backends.mps.is_available()
# experiments/attia_cnn.py and experiments/hubert_probe.py pick mps when available, else cpu.
device = "mps" if mps else "cpu"
lines.append(f"torch device: {device} (cuda available: {cuda}, mps available: {mps})")
open(out, "w").write("\n".join(lines) + "\n")
print(f"wrote {out}:")
print("\n".join("  " + l for l in lines))
PY
fi

if [ "$MODE" = check ]; then
    echo "CHECK PASS (prerequisites present, environment recorded; --check-only, no step run)"
    exit 0
fi
echo "CHECK PASS"

# ------------------------------------------------------------------ 3. caches
# A compute step that finds one of these files reuses it instead of computing from the raw ECGs:
#   results/hubert_emb*.npz   experiments/hubert_probe.py embeddings_for() embeds only the records missing
#                             from the cache of its checkpoint (emb_cache_path).
# Every other file a step reads in results/ is written by an earlier step of this run.
echo
echo "== caches a compute step would reuse =="
shopt -s nullglob
caches=("$CODE_DIR"/results/hubert_emb*.npz)
shopt -u nullglob
# Set aside beside the raw inputs, outside results/ and outside the deposit, and kept, so the
# reproduction comparison can read the cache of the run before.
ASIDE="${PTBXL_DIR%/}/_run_all_aside/$(date +%Y%m%d-%H%M%S)"
if [ "${#caches[@]}" -eq 0 ]; then
    echo "  none present"
else
    for c in "${caches[@]}"; do
        if [ "$MODE" = dry ]; then
            echo "  would move $c to $ASIDE/"
        else
            mkdir -p "$ASIDE"
            mv "$c" "$ASIDE/"
            echo "  moved $c to $ASIDE/"
        fi
    done
fi

# ------------------------------------------------------------------ 4. compute steps
run_step() {
    local label="$1"; shift
    echo
    echo "== $label =="
    if [ "$MODE" = dry ]; then
        echo "  would run: python3 -u -m $*"
    else
        python3 -u -m "$@"
    fi
}
run_step "record-level cohort and split manifests (manifests/)" experiments.export_manifests
run_step "HuBERT-ECG embeddings + linear probe (writes results/hubert_emb.npz)" experiments.hubert_probe
run_step "Table 1: benchmark on the seed-0 draw (BTTR vs CP vs CNN vs HuBERT vs clinical vs ridge logistic on the flattened beat)" experiments.final_eval
run_step "parameter counts of the CNN, BTTR, CP surrogate and ridge logistic against the training patients per fold (results/model_params.csv)" experiments.cnn_params
run_step "Table 2: paired differences with 95% intervals" experiments.paired_test
run_step "all methods over the ten matched control draws" experiments.benchmark_draws
run_step "Table 3: alignment ablation, BTTR and CNN under both protocols" experiments.matched_ablation
run_step "paired CIs of the ten-draw mean differences (pooled patient bootstrap)" experiments.pooled_paired
# The probe of every other HuBERT-ECG checkpoint, under the same draws, folds and bootstraps as the small one;
# each writes files of its own (<file>_<name>.csv / .npz, experiments/hubert_probe.py checkpoint_file).
for ckpt in "${HUBERT_CHECKPOINTS[@]:1}"; do
    run_step "HuBERT-ECG $ckpt: embeddings + linear probe" experiments.hubert_probe --checkpoint "$ckpt"
    run_step "HuBERT-ECG $ckpt: seed-0 draw, probe AUROC with 95% CI (Table 1)" experiments.final_eval --checkpoint "$ckpt"
    run_step "HuBERT-ECG $ckpt: paired BTTR minus probe on the seed-0 draw (Table 2)" experiments.paired_test --checkpoint "$ckpt"
    run_step "HuBERT-ECG $ckpt: BTTR and the probes over the ten matched control draws" experiments.benchmark_draws --checkpoint "$ckpt"
    run_step "HuBERT-ECG $ckpt: pooled paired CIs of BTTR minus the probes" experiments.pooled_paired --checkpoint "$ckpt"
done
run_step "pooled patient-bootstrap CI of each method's ten-draw mean AUROC, every checkpoint and the alignment arms (results/pooled_auroc_ci.csv)" experiments.pooled_auroc_ci
run_step "coverage under the null of the pooled 95% CIs of the mean AUROC and of the paired difference, on the real draws (results/pooled_ci_coverage.csv)" experiments.pooled_ci_coverage
# After the checkpoint loop, so the embedding cache of every checkpoint holds the full cohorts' records.
run_step "earlier AF counts, the benchmark on the three restricted cohorts with every checkpoint's probes, and the group comparison (results/confounders_*.csv)" experiments.confounders
run_step "the prior-AF restriction against random removals of the same number of positive patients, scores held fixed and BTTR refit (results/prior_af_diagnosis.csv)" experiments.prior_af_diagnosis
run_step "sampling rate, 50 Hz notch and beat window: BTTR at 100 Hz without the notch, the benchmark at 500 Hz without the HuBERT-ECG probes, BTTR at 500 Hz without the notch, and BTTR, CP, the ridge and the CNN rerun with the 400/400 ms window (the other methods' scores taken from the main benchmark), BTTR's window shares and paired CIs against the main setting (results/rate_window*.csv)" experiments.rate_window
run_step "tensorisation comparison + the K sweep (ten draws)" experiments.harden_afsr
run_step "map-stability r, its permutation nulls and BTTR minus ridge + symmetric-tuning AUROC" experiments.run_analyses
run_step "robustness to perturbed input + BTTR false positives and negatives (results/robustness*.csv)" experiments.robustness
run_step "block-map fits and figures (primary + secondary)" experiments.interpret_afsr
run_step "per-block contributions of the seed-0 fits (results/block_contributions.csv)" experiments.block_contributions
run_step "temporal weight fractions (atrial/QRS/ST/T), against uniform weight, over the ten draws" experiments.weight_fractions
run_step "detection-context cohort" experiments.run --task detect --per-class 150
run_step "detection-context cohort, same records on the 100 Hz median beat (results/results_detect_100hz_median_beat.csv)" experiments.run --task detect --per-class 150 --lowres --tensorisation median_beat
run_step "nested-CV robustness cross-check" experiments.nested_afsr
run_step "graphical-abstract ECG trace (results/graphical_abstract_trace.npz)" experiments.graphical_abstract --write-trace

# ------------------------------------------------------------------ 5. figures
echo
echo "== figures from results/ (paper.py) =="
if [ "$MODE" = dry ]; then
    echo "  would run: python3 -u paper.py"
    echo
    echo "DRY RUN: nothing moved, nothing run"
    exit 0
fi
python3 -u paper.py
echo
echo "run_all.sh DONE: results/, manifests/ and the figures rebuilt from $PTBXL_DIR"
