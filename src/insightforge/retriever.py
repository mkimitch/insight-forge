"""Custom retriever that routes queries to precomputed metric documents."""

from __future__ import annotations

from typing import Any, List, Sequence, Set

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from insightforge.kb import MetricDoc

# Keyword → category mapping for intent detection
_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "summary": [
        "total",
        "overall",
        "average",
        "mean",
        "median",
        "standard deviation",
        "std",
        "minimum",
        "maximum",
        "how much",
        "transaction",
        "all data",
        "all sales",
    ],
    "time": [
        "time",
        "trend",
        "monthly",
        "weekly",
        "quarterly",
        "over time",
        "growth",
        "year",
        "month",
        "date",
        "period",
    ],
    "region": [
        "region",
        "regional",
        "area",
        "north",
        "south",
        "east",
        "west",
        "geography",
        "location",
    ],
    "product": [
        "product",
        "widget",
        "item",
        "category",
        "sku",
    ],
    "customer": [
        "customer",
        "age",
        "age group",
        "gender",
        "segment",
        "demographic",
        "young",
        "old",
        "male",
        "female",
        "revenue by age",
    ],
    "satisfaction": [
        "satisfaction",
        "rating",
        "happy",
        "unhappy",
        "score",
        "nps",
        "feedback",
    ],
}


def _detect_categories(query: str) -> Set[str]:
    """Return the set of categories relevant to the user's query."""
    q = query.lower()
    cats: Set[str] = set()
    for category, keywords in _CATEGORY_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            cats.add(category)
    if not cats:
        cats = {"summary"}
    return cats


class StatsRetriever(BaseRetriever):
    """Keyword-based retriever over precomputed MetricDoc facts.

    Satisfies the capstone requirement for a *custom retriever* that
    extracts relevant statistics from the knowledge base.
    """

    docs: Sequence[MetricDoc] = Field(default_factory=list)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
    ) -> List[Document]:
        """Return all MetricDoc facts whose category matches the detected query intent.

        Falls back to returning every document when no category keyword is matched.
        """
        categories = _detect_categories(query)
        selected = [d for d in self.docs if d.category in categories]

        # If nothing matched a specific category, fall back to everything
        if not selected:
            selected = list(self.docs)

        return [
            Document(
                page_content=d.text,
                metadata={"doc_id": d.doc_id, "category": d.category, **d.metadata},
            )
            for d in selected
        ]
