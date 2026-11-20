#!/usr/bin/env bash
# Uploads the CDP1 planner code as a PRIVATE Kaggle dataset and pushes the
# ablation kernel (private, GPU). Afterwards the run happens on Kaggle; your
# PC can go offline. Requires the official CLI: pip install kaggle, and
# ~/.kaggle/kaggle.json (or KAGGLE_USERNAME / KAGGLE_KEY).
#
#   ./kaggle_ablation/push_to_kaggle.sh            # upload code + start run
#   ./kaggle_ablation/push_to_kaggle.sh status     # is it still running?
#   ./kaggle_ablation/push_to_kaggle.sh fetch      # download results to kaggle_ablation/output/
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
BUILD="$HERE/build"
DATASET_SLUG="cdp1-deconfliction-src"
KERNEL_SLUG="cdp1-strategic-ablation"

USER_NAME="${KAGGLE_USERNAME:-$(kaggle config view 2>/dev/null | awk -F': ' '/username/{print $2}' | tr -d ' ')}"
[ -n "$USER_NAME" ] || { echo "Could not find your Kaggle username (kaggle config view)."; exit 1; }

case "${1:-push}" in
  status) kaggle kernels status "$USER_NAME/$KERNEL_SLUG"; exit ;;
  fetch)  mkdir -p "$HERE/output"; kaggle kernels output "$USER_NAME/$KERNEL_SLUG" -p "$HERE/output"
          echo "Results in $HERE/output (see report/SUMMARY.md)"; exit ;;
esac

rm -rf "$BUILD"; mkdir -p "$BUILD/dataset" "$BUILD/kernel"

# 1. Code bundle (planner code + drone dataset + study scripts) -----------------
python3 - "$ROOT" "$BUILD/dataset/cdp1_src.zip" <<'EOF'
import sys, zipfile, pathlib
root, dst = pathlib.Path(sys.argv[1]), sys.argv[2]
ud = root / "uav_deconfliction"
# Only the project's own code: top-level modules + the d4orm package (never .venv/).
files = sorted(ud.glob("*.py")) + sorted(p for p in (ud / "d4orm").rglob("*.py") if "__pycache__" not in p.parts)
files += [root / "pre-flight_registration" / "drone_specs_dataset.json",
          root / "kaggle_ablation" / "ablation_study.py", root / "kaggle_ablation" / "analyze.py"]
# Resume support: results fetched from an earlier run are shipped back so those runs are skipped.
previous = sorted((root / "kaggle_ablation" / "output").glob("results_*.csv"))
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, f.relative_to(root))
    for f in previous:
        z.write(f, f"kaggle_ablation/previous/{f.name}")
        print(f"including previous results {f.name} (delete kaggle_ablation/output/ to start fresh)")
print(f"bundled {len(files)} files -> {dst}")
EOF

cat > "$BUILD/dataset/dataset-metadata.json" <<EOF
{"title": "CDP1 deconfliction source", "id": "$USER_NAME/$DATASET_SLUG",
 "licenses": [{"name": "other"}]}
EOF

if kaggle datasets status "$USER_NAME/$DATASET_SLUG" >/dev/null 2>&1; then
  kaggle datasets version -p "$BUILD/dataset" -m "code update $(date -Iseconds)"
else
  kaggle datasets create -p "$BUILD/dataset"        # private by default
fi

echo "Waiting for Kaggle to process the dataset..."
for _ in $(seq 1 30); do
  s="$(kaggle datasets status "$USER_NAME/$DATASET_SLUG" 2>/dev/null || true)"
  echo "  $s"; [[ "$s" == *ready* ]] && break; sleep 10
done

# 2. Kernel (private, GPU, internet for a JAX-CUDA install if needed) -----------
cp "$HERE/kernel/run_ablation.py" "$BUILD/kernel/"
cat > "$BUILD/kernel/kernel-metadata.json" <<EOF
{
  "id": "$USER_NAME/$KERNEL_SLUG",
  "title": "CDP1 strategic ablation",
  "code_file": "run_ablation.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": ["$USER_NAME/$DATASET_SLUG"],
  "competition_sources": [],
  "kernel_sources": []
}
EOF
kaggle kernels push -p "$BUILD/kernel"
echo
echo "Running on Kaggle: https://www.kaggle.com/code/$USER_NAME/$KERNEL_SLUG"
echo "Check:  $0 status      Download when complete:  $0 fetch"
