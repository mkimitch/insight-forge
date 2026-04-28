"""Knowledge base — load precomputed docs from artifacts/docs.jsonl."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

from insightforge.config import DOCS_PATH


@dataclass(frozen=True)
class MetricDoc:
    """A single fact produced by build_kb.py."""

    doc_id: str
    category: str
    text: str
    metadata: dict


def _infer_category(meta: dict) -> str:
    """Map metadata 'type' field to a broad retrieval category."""
    t = meta.get("type", "")
    if t.startswith("sales_by_month") or "time" in t:
        return "time"
    if "region" in t:
        return "region"
    if "product" in t:
        return "product"
    if "gender" in t or "age" in t or "demographic" in t or "age_group" in t:
        return "customer"
    if "satisfaction" in t:
        return "satisfaction"
    return "summary"


def load_docs(path: Path = DOCS_PATH) -> List[MetricDoc]:
    """Read docs.jsonl and return a list of MetricDoc objects."""
    docs: List[MetricDoc] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            docs.append(
                MetricDoc(
                    doc_id=row["id"],
                    category=_infer_category(row.get("metadata", {})),
                    text=row["text"],
                    metadata=row.get("metadata", {}),
                )
            )
    return docs
