"""Download sentence-transformers model locally (no HF calls needed)."""

import os
from pathlib import Path
from sentence_transformers import SentenceTransformer


def download_model(model_name: str = "all-MiniLM-L6-v2", output_dir: str = "model_cache"):
    """Download model to a specific directory so it works offline."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    print(f"Downloading {model_name} to {output_path}...")

    # Download to cache
    model = SentenceTransformer(model_name)
    model.save(str(output_path))

    print(f"Model saved to: {output_path}")
    print(f"Files: {list(output_path.iterdir())}")
    print("\nDone! The model is now cached locally.")
    print(f"Run: python load_data.py (model will use cached version)")


if __name__ == "__main__":
    download_model()
