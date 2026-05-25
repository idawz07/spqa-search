"""Load SPQA Excel files and prepare records for FAISS indexing."""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class SPQARecord:
    report_id: str
    full_model: str
    serial_number: str
    request_type: str
    affiliation: str
    urgency: str
    status_reason: str
    question: str
    reply: str
    plant: str
    modified_on: Optional[str]
    # Combined text for embedding
    text: str
    # Metadata dict for FAISS
    metadata: dict


def clean_text(text) -> str:
    """Clean zero-width characters and normalize whitespace."""
    if pd.isna(text):
        return ""
    text = str(text)
    # Remove zero-width space (U+200B), zero-width non-joiner (U+200C), etc.
    text = text.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
    text = text.replace("\ufeff", "").replace("\x00", "")
    # Normalize whitespace
    text = " ".join(text.split())
    return text.strip()


def load_excel_file(filepath: Path) -> pd.DataFrame:
    """Load a single Excel file and clean the dataframe."""
    df = pd.read_excel(filepath, engine="openpyxl")

    # Clean text columns
    text_cols = [
        "Question, Problem(Issue), Purpose of Request",
        "Reply, Solution, Recommendation",
        "Affiliation(DB)",
        "Full Model",
        "Serial Number",
        "Request Type",
        "Urgency",
        "Status Reason",
        "Plant",
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].apply(clean_text)

    # Convert dates to strings
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].apply(
                lambda x: x.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(x) else ""
            )

    return df


def load_spqa_records(file_paths: List[Path]) -> List[SPQARecord]:
    """Load SPQA records from one or more Excel files."""
    all_frames = []
    for fp in file_paths:
        df = load_excel_file(fp)
        all_frames.append(df)

    df = pd.concat(all_frames, ignore_index=True)
    print(f"Loaded {len(df)} records from {len(file_paths)} files")

    # Remove exact duplicate Report IDs
    df = df.drop_duplicates(subset="Report ID", keep="first")
    print(f"After dedup: {len(df)} records")

    records = []
    for _, row in df.iterrows():
        report_id = clean_text(row["Report ID"])
        question = clean_text(row["Question, Problem(Issue), Purpose of Request"])
        reply = clean_text(row["Reply, Solution, Recommendation"])

        # Build combined text: important fields first
        parts = [question]
        if reply:
            parts.append(reply)
        if row.get("Full Model"):
            parts.append(f"Model: {clean_text(row['Full Model'])}")
        if row.get("Serial Number"):
            parts.append(f"Serial: {clean_text(row['Serial Number'])}")
        if row.get("Request Type"):
            parts.append(f"Type: {clean_text(row['Request Type'])}")
        if row.get("Affiliation(DB)"):
            parts.append(f"Affiliation: {clean_text(row['Affiliation(DB)'])}")
        if row.get("Urgency"):
            parts.append(f"Urgency: {clean_text(row['Urgency'])}")

        text = " | ".join(parts)

        record = SPQARecord(
            report_id=report_id,
            full_model=clean_text(row["Full Model"]),
            serial_number=clean_text(row["Serial Number"]),
            request_type=clean_text(row["Request Type"]),
            affiliation=clean_text(row["Affiliation(DB)"]),
            urgency=clean_text(row["Urgency"]),
            status_reason=clean_text(row["Status Reason"]),
            question=question,
            reply=reply,
            plant=clean_text(row["Plant"]),
            modified_on=row.get("Modified On", ""),
            text=text,
            metadata={
                "Report ID": report_id,
                "Full Model": clean_text(row["Full Model"]),
                "Serial Number": clean_text(row["Serial Number"]),
                "Request Type": clean_text(row["Request Type"]),
                "Affiliation(DB)": clean_text(row["Affiliation(DB)"]),
                "Urgency": clean_text(row["Urgency"]),
                "Status Reason": clean_text(row["Status Reason"]),
                "Plant": clean_text(row["Plant"]),
                "Modified On": row.get("Modified On", ""),
            },
        )
        records.append(record)

    return records


if __name__ == "__main__":
    import sys

    file_paths = []
    for f in Path(".").glob("*.xlsx"):
        if "SPQA" in f.name:
            file_paths.append(f)

    if not file_paths:
        print("No SPQA Excel files found in current directory.")
        sys.exit(1)

    records = load_spqa_records(file_paths)

    # Save to JSON
    import json

    output = {
        "records": [r.__dict__ for r in records],
        "stats": {
            "total": len(records),
            "with_reply": sum(1 for r in records if r.reply),
            "models": len(set(r.full_model for r in records)),
        },
    }
    with open("spqa_records.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"Saved to spqa_records.json ({output['stats']['total']} records)")
