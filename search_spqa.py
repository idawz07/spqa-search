"""Semantic search over SPQA records."""

import pickle
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer


class SPQAIndex:
    def __init__(self, index_dir: Path = Path("spqa_index")):
        self.index_dir = index_dir
        self.index = faiss.read_index(str(index_dir / "spqa.faiss"))
        with open(index_dir / "spqa_meta.pkl", "rb") as f:
            self.meta = pickle.load(f)
        self.model = SentenceTransformer(self.meta["model_name"])
        self.texts = self.meta["texts"]
        self.records = self.meta["records"]

    def search(self, query: str, top_k: int = 10,
               filter_model: str = None,
               filter_reply: bool = None) -> list:
        """Search for similar SPQA records.

        Args:
            query: Search query
            top_k: Number of results
            filter_model: Filter by Full Model (e.g. "WH716-1")
            filter_reply: If True, only return records with a reply
        """
        # Encode query
        q = self.model.encode(query).reshape(1, -1).astype("float32")
        q = q / np.linalg.norm(q, axis=1, keepdims=True)

        # Get scores and indices
        scores, indices = self.index.search(q, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            rec = self.records[idx]
            results.append({
                "score": float(score),
                "record": rec,
            })

        # Apply filters
        if filter_model:
            results = [r for r in results
                       if r["record"]["metadata"].get("Full Model") == filter_model]
        if filter_reply:
            results = [r for r in results
                       if r["record"]["reply"]]

        return results

    def display(self, results: list, max_chars: int = 500):
        """Pretty-print search results."""
        for i, r in enumerate(results, 1):
            rec = r["record"]
            print(f"\n{'='*70}")
            print(f"[{i}] Score: {r['score']:.4f}")
            print(f"    Report ID: {rec['metadata']['Report ID']}")
            print(f"    Model: {rec['metadata']['Full Model']}")
            print(f"    Serial:  {rec['metadata']['Serial Number']}")
            print(f"    Type:    {rec['metadata']['Request Type']}")
            print(f"    Urgency: {rec['metadata']['Urgency']}")
            if rec["metadata"].get("Plant"):
                print(f"    Plant:   {rec['metadata']['Plant']}")
            print(f"\n    Question:")
            print(f"      {rec['question'][:max_chars]}")
            if rec["reply"]:
                print(f"\n    Reply:")
                print(f"      {rec['reply'][:max_chars]}")


if __name__ == "__main__":
    index = SPQAIndex()

    # Demo queries
    queries = [
        "part number not available alternative",
        "engine starting kit model SAA6D170",
        "OEM part replacement machine down",
        "SAP master creation description",
        "WH716-1 parts code",
    ]

    for q in queries:
        print(f"\n>>> Query: {q}")
        results = index.search(q, top_k=5)
        index.display(results, max_chars=600)
