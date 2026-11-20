"""Kaggle kernel: CDP1 strategic deconfliction ablation study.

Runs on Kaggle's servers after `kaggle kernels push` -- your PC can be off.
Outputs (in /kaggle/working, downloadable with `kaggle kernels output`):
  results_jax.csv, results_search.csv   raw per-run rows
  report/SUMMARY.md + *.png + *.csv      Pareto fronts and ablation tables
  logs/*.log                             worker logs
"""

import glob
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

DEADLINE_H = float(os.environ.get("CDP1_DEADLINE_H", "10.5"))  # Kaggle hard limit is 12 h; leave time for the report
WORK = Path("/kaggle/working")
SRC = Path("/tmp/cdp1")
LOGS = WORK / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, **kw)


# 1. Find the code from the attached private dataset ---------------------------
def locate_source():
    hits = glob.glob("/kaggle/input/**/kaggle_ablation/ablation_study.py", recursive=True)
    if hits:
        root = Path(hits[0]).parent.parent
        shutil.copytree(root, SRC, dirs_exist_ok=True)
        return
    zips = glob.glob("/kaggle/input/**/cdp1_src.zip", recursive=True)
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(SRC)
        return
    sh("find /kaggle/input -maxdepth 4 | head -50")
    raise SystemExit("CDP1 source not found in /kaggle/input -- is the dataset attached?")


locate_source()
print("source:", sorted(p.name for p in SRC.iterdir()), flush=True)

# 2. Make sure JAX sees the GPU --------------------------------------------------
probe = "import jax; print(jax.default_backend())"
backend = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True).stdout.strip()
print("JAX backend before install:", backend or "(jax missing)", flush=True)
if backend != "gpu":
    sh(f"{sys.executable} -m pip install -q -U 'jax[cuda12]' flax")
    backend = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True).stdout.strip()
    print("JAX backend after install:", backend, flush=True)
    if backend != "gpu":
        print("WARNING: no GPU for JAX -- check Settings > Accelerator. Continuing on CPU.", flush=True)
sh("nvidia-smi -L || true")
sh(f"{sys.executable} -m pip install -q tabulate || true")

runner = SRC / "kaggle_ablation" / "ablation_study.py"

# Resume: results from an earlier Kaggle run (bundled by push_to_kaggle.sh from
# kaggle_ablation/output/) are copied in, and the runner skips those runs.
for prev in sorted((SRC / "kaggle_ablation" / "previous").glob("results_*.csv")):
    shutil.copy(prev, WORK / prev.name)
    print(f"resuming from previous run: {prev.name}", flush=True)

# 3. Smoke test: fail fast if anything is broken --------------------------------
sh(f"{sys.executable} {runner} --smoke --out {WORK / 'smoke.csv'} --timeout 300")
import csv  # noqa: E402
with open(WORK / "smoke.csv") as f:
    smoke = list(csv.DictReader(f))
bad = [r for r in smoke if r["status"] != "ok"]
print(f"smoke: {len(smoke) - len(bad)}/{len(smoke)} ok", flush=True)
if len(bad) > len(smoke) // 2:
    raise SystemExit(f"smoke test failed: {bad[:3]}")

# 4. Full study: GPU worker (JAX planners) + CPU worker (search planners) -------
env_cpu = dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
workers = {
    "jax": subprocess.Popen(
        [sys.executable, str(runner), "--stages", "A", "B", "C", "D", "--group", "jax",
         "--out", str(WORK / "results_jax.csv")],
        stdout=open(LOGS / "jax.log", "w"), stderr=subprocess.STDOUT),
    "search": subprocess.Popen(
        [sys.executable, str(runner), "--stages", "A", "--group", "search",
         "--out", str(WORK / "results_search.csv")],
        stdout=open(LOGS / "search.log", "w"), stderr=subprocess.STDOUT, env=env_cpu),
}

deadline = T0 + DEADLINE_H * 3600
while any(p.poll() is None for p in workers.values()):
    time.sleep(60)
    for name in workers:
        lines = (LOGS / f"{name}.log").read_text(errors="ignore").strip().splitlines()
        print(f"[{(time.time() - T0) / 60:6.1f} min] {name}: {lines[-1] if lines else '(starting)'}", flush=True)
    if time.time() > deadline:
        print(f"Deadline of {DEADLINE_H} h reached -- stopping workers; partial results are kept.", flush=True)
        for p in workers.values():
            if p.poll() is None:
                p.terminate()
        time.sleep(10)
        break

for name, p in workers.items():
    print(f"{name} worker exit code: {p.poll()}", flush=True)

# 5. Analysis ---------------------------------------------------------------------
try:
    sh(f"{sys.executable} {SRC / 'kaggle_ablation' / 'analyze.py'} "
       f"{WORK / 'results_jax.csv'} {WORK / 'results_search.csv'} --out {WORK / 'report'}")
except subprocess.CalledProcessError as exc:  # raw CSVs are still in the output
    print(f"analysis failed ({exc}); raw results are kept -- run analyze.py locally", flush=True)
print(f"Done in {(time.time() - T0) / 3600:.2f} h", flush=True)
