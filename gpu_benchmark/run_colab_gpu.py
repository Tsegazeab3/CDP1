#!/usr/bin/env python3
"""Colab GPU Runner Script for CDP1 Strategic Deconfliction.

Run this script directly in Google Colab (or on any GPU machine) with:
    python run_colab_gpu.py
"""

import glob
import os
import subprocess
import sys
import zipfile


def setup_and_run():
    print("=" * 65)
    print("🛸 CDP1 STRATEGIC DECONFLICTION - COLAB GPU BENCHMARK RUNNER")
    print("=" * 65)

    # 1. Locate cdp1_gpu_bench.zip
    candidates = [
        "cdp1_gpu_bench.zip",
        "/content/cdp1_gpu_bench.zip",
        "/content/drive/MyDrive/cdp1_gpu_bench.zip",
        "/kaggle/input/**/cdp1_gpu_bench.zip",
    ]
    zip_path = None
    for pattern in candidates:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            zip_path = matches[0]
            break

    target_dir = "cdp1_gpu_bench"
    if not os.path.exists(target_dir):
        if zip_path and os.path.exists(zip_path):
            print(f"📦 Found package at: {zip_path}")
            print("Extracting files...")
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(".")
            print("✓ Extracted successfully.")
        else:
            print(f"❌ Error: Could not find 'cdp1_gpu_bench.zip' in current directory or /content/")
            print("Please upload 'cdp1_gpu_bench.zip' to Colab and run again.")
            sys.exit(1)

    os.chdir(target_dir)

    # 2. Check JAX and GPU
    print("\n🔍 Checking JAX and GPU hardware...")
    try:
        import jax
        devices = jax.devices()
        backend = jax.default_backend()
        print(f"✓ JAX Version: {jax.__version__}")
        print(f"✓ Active Backend: {backend.upper()}")
        print(f"✓ Available Devices: {devices}")
        if backend != "gpu":
            print("\n⚠️ WARNING: JAX is running on CPU, not GPU!")
            print("In Google Colab, go to: Runtime -> Change runtime type -> Select T4 GPU -> Save.")
    except ImportError:
        print("Installing GPU dependencies...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-gpu.txt"])
        import jax

    # 3. Run the right benchmark file (gpu_benchmark.py)
    bench_script = "gpu_benchmark.py"
    if not os.path.exists(bench_script):
        print(f"❌ Error: {bench_script} not found in {os.getcwd()}")
        sys.exit(1)

    print("\n" + "=" * 65)
    print("🚀 RUNNING D4ORM & D4ORM-D 10-DRONE BENCHMARK ON GPU")
    print("=" * 65)

    cmd = [
        sys.executable,
        bench_script,
        "--drones", "10",
        "--methods", "d4orm", "d4orm-d", "sipp",
        "--sensors", "RTK_GPS",
        "--samples", "64",
        "--steps", "20",
        "--iters", "5",
        "--out", "colab_gpu_results.csv",
    ]

    print(f"Executing: {' '.join(cmd)}\n")
    proc = subprocess.run(cmd)
    if proc.returncode == 0:
        print("\n" + "=" * 65)
        print("✓ Benchmark completed successfully!")
        print(f"✓ Results exported to: {os.path.join(os.getcwd(), 'colab_gpu_results.csv')}")
        print("=" * 65)
    else:
        sys.exit(proc.returncode)


if __name__ == "__main__":
    setup_and_run()
