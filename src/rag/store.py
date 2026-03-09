"""
Lightweight RAG: index PubMed/ClinicalTrials snippets in a vector store (Chroma when available).
Used for Task 4 (cure hypothesis) and Literature Synthesis meta-agent.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Optional

logger = logging.getLogger(__name__)


def get_rag_store(persist_dir: str = "data/rag_chroma", enabled: bool = True):
    """Return RAG store if chromadb available and enabled; else None."""
    if not enabled:
        return None
    try:
        import chromadb
        from chromadb.config import Settings as ChromaSettings
    except ImportError:
        logger.debug("chromadb not installed; RAG disabled")
        return None
    persist = Path(persist_dir)
    persist.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist), settings=ChromaSettings(anonymized_telemetry=False))
    collection = client.get_or_create_collection("aging_cure_docs", metadata={"description": "Literature and trial snippets"})
    return RAGStore(collection)


class RAGStore:
    """Thin wrapper over Chroma collection for add and query."""

    def __init__(self, collection: Any):
        self._collection = collection

    def add(
        self,
        ids: List[str],
        documents: List[str],
        metadatas: Optional[List[dict]] = None,
    ) -> None:
        if not documents:
            return
        self._collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas or [{}] * len(documents),
        )

    def query(
        self,
        query_text: str,
        n_results: int = 5,
    ) -> dict[str, Any]:
        result = self._collection.query(query_texts=[query_text], n_results=n_results)
        return {
            "documents": result.get("documents", [[]])[0] or [],
            "metadatas": result.get("metadatas", [[]])[0] or [],
        }

    def retrieve_for_prompt(self, query_text: str, n_results: int = 5) -> str:
        """Return concatenated retrieved text for use in LLM prompt."""
        r = self.query(query_text, n_results=n_results)
        docs = r.get("documents", [])
        return "\n\n".join(docs) if docs else ""


def index_from_new_data(new_data: list[dict], web_search: list[dict], store: Optional[RAGStore]) -> None:
    """Index recent new_data and web_search into RAG store."""
    if not store:
        return
    ids = []
    docs = []
    for i, d in enumerate(new_data[:20]):
        text = d.get("title", "") + " " + (d.get("snippet") or d.get("content") or str(d.get("conditions", "")))
        if text.strip():
            ids.append(f"bio_{i}_{hash(text) % 10**8}")
            docs.append(text[:2000])
    for i, d in enumerate(web_search[:10]):
        text = (d.get("title") or "") + " " + (d.get("content") or "")
        if text.strip():
            ids.append(f"web_{i}_{hash(text) % 10**8}")
            docs.append(text[:2000])
    if ids and docs:
        store.add(ids, docs)
