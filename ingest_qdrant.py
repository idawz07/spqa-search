"""Ingest SPQA Excel records into Qdrant using remote BGE-M3 embedding server."""

import json
import os
import sys
import time
import requests
import pandas as pd
from pathlib import Path

EMBED_URL = os.environ.get("EMBED_URL", "http://localhost:6000/embed")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "spqa_documents")
VECTOR_SIZE = 1024
EMBED_BATCH = 100
UPSERT_BATCH = 500


def clean_text(text) -> str:
    if pd.isna(text):
        return ""
    text = str(text)
    text = text.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
    text = text.replace("\ufeff", "").replace("\x00", "")
    return " ".join(text.split())


def load_records(file_paths: list[Path]) -> list[dict]:
    frames = []
    for fp in file_paths:
        df = pd.read_excel(fp, engine="openpyxl")
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = df[col].apply(lambda x: x.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(x) else "")
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].apply(clean_text)
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    print(f"Loaded {len(df)} records from {len(file_paths)} files")
    df = df.drop_duplicates(subset="Report ID", keep="first")
    print(f"After dedup: {len(df)} records")

    records = []
    for _, row in df.iterrows():
        question = clean_text(row.get("Question, Problem(Issue), Purpose of Request", ""))
        reply = clean_text(row.get("Reply, Solution, Recommendation", ""))
        full_model = clean_text(row.get("Full Model", ""))
        serial = clean_text(row.get("Serial Number", ""))
        req_type = clean_text(row.get("Request Type", ""))
        affiliation = clean_text(row.get("Affiliation(DB)", ""))
        urgency = clean_text(row.get("Urgency", ""))
        status = clean_text(row.get("Status", ""))
        plant = clean_text(row.get("Plant", ""))

        parts = [question]
        if reply:
            parts.append(reply)
        if full_model:
            parts.append(f"Model: {full_model}")
        if serial:
            parts.append(f"Serial: {serial}")
        if req_type:
            parts.append(f"Type: {req_type}")
        if affiliation:
            parts.append(f"Affiliation: {affiliation}")
        if urgency:
            parts.append(f"Urgency: {urgency}")

        records.append({
            "report_id": clean_text(row.get("Report ID", "")),
            "content": " | ".join(parts),
            "question": question,
            "reply": reply,
            "full_model": full_model,
            "serial_number": serial,
            "request_type": req_type,
            "affiliation": affiliation,
            "affiliation_d365": clean_text(row.get("Affiliation(D365)", "")),
            "urgency": urgency,
            "status": status,
            "plant": plant,
            "status_reason": clean_text(row.get("Status Reason", "")),
            "title": clean_text(row.get("Title", "")),
            "request_date": clean_text(row.get("Request Date", "")),
            "replied_completion_date": clean_text(row.get("Replied Completion Date", "")),
            "issued_reception_date": clean_text(row.get("Issued Reception Date", "")),
            "issued_completion_date": clean_text(row.get("Issued Completion Date", "")),
            "confirmed_reception_date": clean_text(row.get("Confirmed Reception Date", "")),
            "replied_reception_date": clean_text(row.get("Replied Reception Date", "")),
            "modified_on": clean_text(row.get("Modified On", "")),
            "record_created_on": clean_text(row.get("Record Created On", "")),
            "confirmed_completion_date": clean_text(row.get("Confirmed Completion Date", "")),
            "approved_completion_date": clean_text(row.get("Approved Completion Date", "")),
            "approved_reception_date": clean_text(row.get("Approved Reception Date", "")),
            "closed_date": clean_text(row.get("Closed Date", "")),
            "approved_team": clean_text(row.get("Approved Team", "")),
            "approved_user": clean_text(row.get("Approved User", "")),
            "confirmed_team": clean_text(row.get("Confirmed Team", "")),
            "confirmed_user": clean_text(row.get("Confirmed User", "")),
            "issued_team": clean_text(row.get("Issued Team", "")),
            "issued_user": clean_text(row.get("Issued User", "")),
            "replied_team": clean_text(row.get("Replied Team", "")),
            "replied_user": clean_text(row.get("Replied User", "")),
            "queue": clean_text(row.get("Queue", "")),
        })

    return records


def check_health():
    for name, url in [("Embedding", EMBED_URL.replace("/embed", "/health")), ("Qdrant", f"{QDRANT_URL}/collections")]:
        try:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            print(f"  {name}: OK")
        except Exception as e:
            print(f"  {name}: FAIL ({e})")
            sys.exit(1)


def create_collection():
    exists_resp = requests.get(f"{QDRANT_URL}/collections")
    if exists_resp.ok and COLLECTION in exists_resp.json().get("result", []):
        confirm = input(f"\nCollection '{COLLECTION}' already exists. Delete and recreate? (y/N): ")
        if confirm.lower() == "y":
            requests.delete(f"{QDRANT_URL}/collections/{COLLECTION}")
            print("  Deleted existing collection")
        else:
            print("  Keeping existing collection. Append mode.")
            return False
    requests.put(
        f"{QDRANT_URL}/collections/{COLLECTION}",
        json={
            "vectors": {"size": VECTOR_SIZE, "distance": "Cosine"},
            "hnsw_config": {"m": 16, "ef_construct": 100},
        },
        timeout=30,
    )
    print(f"  Created collection '{COLLECTION}' ({VECTOR_SIZE}-dim, Cosine)")
    return True


def create_payload_indexes():
    for field in ["full_model", "request_type", "urgency", "plant", "status"]:
        requests.put(
            f"{QDRANT_URL}/collections/{COLLECTION}/index",
            json={"field_name": field, "field_schema": "keyword"},
            timeout=10,
        )
    print(f"  Created keyword indexes on: full_model, request_type, urgency, plant, status")


def embed_batch(texts: list[str]) -> list[list[float]]:
    r = requests.post(
        EMBED_URL,
        json={"texts": texts, "normalize": True},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["embeddings"]


def upsert_batch(points: list[dict]):
    requests.put(
        f"{QDRANT_URL}/collections/{COLLECTION}/points?wait=true",
        json={"points": points},
        timeout=120,
    )


def main():
    base = Path(__file__).parent
    xlsx_files = sorted(base.glob("*.xlsx"))
    if not xlsx_files:
        print("No .xlsx files found.")
        sys.exit(1)

    print("=== Checking services ===")
    check_health()

    print("\n=== Loading records ===")
    records = load_records(xlsx_files)
    if not records:
        print("No records to ingest.")
        sys.exit(0)

    print(f"\n=== Creating collection ===")
    is_new = create_collection()

    print(f"\n=== Embedding ({len(records)} records, batch size {EMBED_BATCH}) ===")
    all_vectors = []
    start = time.time()
    for i in range(0, len(records), EMBED_BATCH):
        batch = records[i : i + EMBED_BATCH]
        vectors = embed_batch([r["content"] for r in batch])
        all_vectors.extend(vectors)
        if (i // EMBED_BATCH) % 10 == 0:
            elapsed = time.time() - start
            rate = (i + len(batch)) / elapsed if elapsed > 0 else 0
            print(f"  Embedded {min(i + len(batch), len(records)):,}/{len(records):,} ({rate:.0f} rec/s)")

    print(f"\n=== Upserting to Qdrant (batch size {UPSERT_BATCH}) ===")
    start = time.time()
    for i in range(0, len(records), UPSERT_BATCH):
        batch_records = records[i : i + UPSERT_BATCH]
        batch_vectors = all_vectors[i : i + UPSERT_BATCH]
        points = []
        for j, rec in enumerate(batch_records):
            points.append({
                "id": int(rec["report_id"]) if rec["report_id"].isdigit() else hash(rec["report_id"]) & 0xFFFFFFFF,
                "vector": batch_vectors[j],
                "payload": rec,
            })
        upsert_batch(points)
        if (i // UPSERT_BATCH) % 5 == 0:
            elapsed = time.time() - start
            rate = (i + len(batch_records)) / elapsed if elapsed > 0 else 0
            print(f"  Upserted {min(i + len(batch_records), len(records)):,}/{len(records):,} ({rate:.0f} rec/s)")

    print(f"\n=== Creating payload indexes ===")
    create_payload_indexes()

    total_time = time.time() - start
    print(f"\n=== DONE ===")
    print(f"  Total records: {len(records):,}")
    print(f"  Total time: {total_time:.0f}s")
    print(f"\nVerify: curl {QDRANT_URL}/collections/{COLLECTION}")


if __name__ == "__main__":
    main()
