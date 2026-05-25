"""Setup script for RTX 5090 machine.

Usage: python setup.py
  - Installs dependencies
  - Downloads model locally (no HF calls)
  - Loads SPQA Excel files
  - Builds FAISS index on GPU
"""

import subprocess
import sys
from pathlib import Path


def run(cmd):
    print(f"\n>>> {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def main():
    base = Path(__file__).parent

    # 1. Install dependencies (ensure CUDA PyTorch)
    print("=== Installing dependencies ===")
    run(f"pip install -r {base}/requirements.txt")

    # 2. Check CUDA
    print("\n=== Checking CUDA ===")
    try:
        import torch
        has_cuda = torch.cuda.is_available()
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA available: {has_cuda}")
        if has_cuda:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    except ImportError:
        print("PyTorch not installed. Installing...")
        run("pip install torch torchvision torchaudio")

    # 3. Download model locally
    print("\n=== Downloading model locally ===")
    run(f"python {base}/download_model.py")

    # 4. Check for Excel files
    xlsx_files = list(base.glob("*.xlsx"))
    if not xlsx_files:
        print(f"\nNo .xlsx files found in {base}")
        print("Copy your Excel files to this folder first.")
        return

    print(f"\nFound {len(xlsx_files)} Excel file(s):")
    for f in xlsx_files:
        print(f"  - {f.name}")

    # 5. Load data
    print("\n=== Loading SPQA data ===")
    run(f"python {base}/load_data.py")

    # 6. Build index
    print("\n=== Building FAISS index on GPU ===")
    run(f"python {base}/create_index.py")

    print("\n=== DONE ===")
    print("\nTo search:")
    print(f"  python {base}/cli_search.py \"your query\"")
    print("\nTo run web UI:")
    print(f"  streamlit run {base}/app_streamlit.py")


if __name__ == "__main__":
    main()
