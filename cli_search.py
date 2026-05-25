"""CLI tool: quick semantic search on SPQA data."""

import sys
import pickle
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Fix Unicode on Windows (cp932 can't encode some chars)
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def main():
    index_dir = Path("spqa_index")
    index = faiss.read_index(str(index_dir / "spqa.faiss"))
    with open(index_dir / "spqa_meta.pkl", "rb") as f:
        meta = pickle.load(f)
    model = SentenceTransformer(meta["model_name"])

    if len(sys.argv) < 2:
        print("Usage: python cli_search.py <query> [top_k]")
        print("  e.g.: python cli_search.py engine kit")
        print("  e.g.: python cli_search.py engine kit 15")
        sys.exit(1)

    query = sys.argv[1]
    top_k = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    # Encode query
    q = model.encode(query).reshape(1, -1).astype("float32")
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    scores, indices = index.search(q, top_k)

    print(f"\nQuery: {query}")
    print(f"Results ({top_k}):\n")

    for i, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
        if idx == -1:
            break
        rec = meta["records"][idx]
        print(f"--- [{i}] Score: {score:.4f} ---")
        print(f"  Report ID: {rec['metadata'].get('Report ID', '')}")
        print(f"  Model: {rec['metadata'].get('Full Model', '')}")
        if rec['metadata'].get('Serial Number'):
            print(f"  Serial: {rec['metadata']['Serial Number']}")
        if rec['metadata'].get('Request Type'):
            print(f"  Type: {rec['metadata']['Request Type']}")
        if rec['metadata'].get('Urgency'):
            print(f"  Urgency: {rec['metadata']['Urgency']}")
        print(f"  Question: {rec['question'][:300]}")
        if rec['reply']:
            print(f"  Reply:    {rec['reply'][:300]}")
        print()


if __name__ == "__main__":
    main()
