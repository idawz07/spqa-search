"""Build FAISS index from SPQA records using sentence-transformers."""

import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer


# Model options (downloaded on first run):
# - all-MiniLM-L6-v2: fast, 384-dim, good quality
# - all-mpnet-base-v2: slower but better quality
MODEL_NAME = "all-MiniLM-L6-v2"
OUTPUT_DIR = Path("spqa_index")
EMBED_DIM = 384

# GPU support (set to True if your RTX 5090 has CUDA PyTorch)
USE_GPU = True


def load_records(path: Path = Path("spqa_records.json")) -> list:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["records"]


def build_index(records: list, index_path: Path):
    """Build and save FAISS index."""
    texts = [r["text"] for r in records]

    # Use GPU if available
    device = "cuda" if USE_GPU else "cpu"
    print(f"Using device: {device}")

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device=device)

    print(f"Embedding {len(texts)} records...")
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype="float32")
    # Normalize for cosine similarity
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    import faiss

    index = faiss.IndexFlatIP(EMBED_DIM)  # Inner product = cosine sim on unit vectors
    index.add(embeddings)

    OUTPUT_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(OUTPUT_DIR / "spqa.faiss"))

    # Save metadata
    import pickle
    meta = {
        "texts": texts,
        "records": records,
        "model_name": MODEL_NAME,
        "model_hash": str(model.get_embedding_dimension()),
        "device": device,
    }
    with open(OUTPUT_DIR / "spqa_meta.pkl", "wb") as f:
        pickle.dump(meta, f)

    print(f"Index saved to {OUTPUT_DIR}")
    print(f"  Vectors: {embeddings.shape}")
    print(f"  Index: {index.d} x {EMBED_DIM} ({index.ntotal} vectors)")
    return index


if __name__ == "__main__":
    records = load_records()
    build_index(records, OUTPUT_DIR)
