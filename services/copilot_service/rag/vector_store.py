"""
Local Persistent Vector Store for Financial Market Intelligence & 30-Year Candle Knowledge.

Uses ChromaDB with an offline dense projection embedding function (Johnson-Lindenstrauss lemma)
to guarantee zero network dependency and fast semantic retrieval across:
  - historical_events_v2: Cataloged global market crises (1992-2023)
  - financial_news_v2: Market news stream
  - candle_knowledge_30y_v1: Multi-decade per-asset candle profiles & crisis outcome digests
  - trading_finance_kb_v1: Trading, technical analysis, risk, and finance concepts
"""

from typing import List, Dict, Any, Optional
import os
from pathlib import Path
import numpy as np
import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from sklearn.feature_extraction.text import HashingVectorizer


class LocalDenseEmbeddingFunction(EmbeddingFunction):
    """
    Stateless, offline dense semantic embedding based on HashingVectorizer
    and Johnson-Lindenstrauss Random Projection (128-dim).
    Guarantees zero network calls and complete offline execution.
    """

    def __init__(self, n_features: int = 128):
        self.n_features = n_features
        self.vectorizer = HashingVectorizer(n_features=512, alternate_sign=False, norm="l2")
        rng = np.random.RandomState(42)
        raw_proj = rng.randn(512, n_features)
        q, _ = np.linalg.qr(raw_proj)
        self.proj_matrix = q

    @staticmethod
    def name() -> str:
        return "local_dense_jl"

    def __call__(self, input: Documents) -> Embeddings:
        if not input:
            return []
        sparse_x = self.vectorizer.transform(input)
        dense = sparse_x.dot(self.proj_matrix)
        norms = np.linalg.norm(dense, axis=1, keepdims=True) + 1e-12
        return (dense / norms).tolist()


class FinancialVectorStore:
    """
    Manages vector embeddings and semantic search across crises, 30-year candle histories,
    news narratives, and trading/finance education concepts.
    """

    def __init__(self, persist_dir: Optional[str] = None):
        default_dir = str(Path(__file__).resolve().parents[3] / "data" / "storage" / "chroma_db")
        self.persist_dir = persist_dir or os.getenv("CHROMA_PERSIST_DIR", default_dir)
        os.makedirs(self.persist_dir, exist_ok=True)

        self.embedding_fn = LocalDenseEmbeddingFunction(n_features=128)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.events_coll = self.client.get_or_create_collection(
            name="historical_events_v2",
            embedding_function=self.embedding_fn,
            metadata={"description": "Historical market crash narratives and event metadata"},
        )
        self.news_coll = self.client.get_or_create_collection(
            name="financial_news_v2",
            embedding_function=self.embedding_fn,
            metadata={"description": "Real-time and historical financial news articles"},
        )
        self.candles_coll = self.client.get_or_create_collection(
            name="candle_knowledge_30y_v1",
            embedding_function=self.embedding_fn,
            metadata={"description": "30-year DB candle summaries and empirical crisis outcomes"},
        )
        self.finance_kb_coll = self.client.get_or_create_collection(
            name="trading_finance_kb_v1",
            embedding_function=self.embedding_fn,
            metadata={"description": "Trading, technical indicators, risk, and finance concepts"},
        )

    def seed_historical_events(self, events: List[Dict[str, Any]]) -> int:
        """Embeds and indexes historical event descriptions into the vector store."""
        if not events:
            return 0

        ids, documents, metadatas = [], [], []
        for e in events:
            event_id = e["id"]
            name = e["name"]
            cat = e["category"]
            start = str(e["start_date"])
            desc = e.get("description", "")

            text = (
                f"Event: {name}. Category: {cat}. Start Date: {start}. "
                f"Severity: {e.get('severity', 'Severe')}. Details: {desc}"
            )
            ids.append(event_id)
            documents.append(text)
            metadatas.append({
                "event_id": event_id,
                "name": name,
                "category": cat,
                "start_date": start,
                "severity": e.get("severity", "Severe"),
            })

        self.events_coll.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(ids)

    def seed_candle_knowledge(self, docs: List[Dict[str, Any]]) -> int:
        """Index 30-year asset candle digests and historical crisis outcomes into ChromaDB."""
        if not docs:
            return 0
        ids = [d["id"] for d in docs]
        texts = [d["text"] for d in docs]
        metas = [d.get("metadata", {}) for d in docs]
        self.candles_coll.upsert(ids=ids, documents=texts, metadatas=metas)
        return len(ids)

    def seed_finance_kb(self, kb_entries: List[Dict[str, Any]]) -> int:
        """Index curated trading, technical analysis, and risk management guides."""
        if not kb_entries:
            return 0
        ids = [e["id"] for e in kb_entries]
        texts = [f"{e['title']} ({e['category']}): {e['content']}" for e in kb_entries]
        metas = [{"title": e["title"], "category": e["category"]} for e in kb_entries]
        self.finance_kb_coll.upsert(ids=ids, documents=texts, metadatas=metas)
        return len(ids)

    def add_news(self, articles: List[Dict[str, Any]]) -> int:
        """Adds financial news articles to the vector index."""
        if not articles:
            return 0

        ids = [a["id"] for a in articles]
        documents = [f"{a['title']}. {a.get('summary', '')} {a.get('content', '')}" for a in articles]
        metadatas = [{
            "source": a.get("source", "Unknown"),
            "published_at": str(a.get("published_at", "")),
            "asset_tags": ",".join(a.get("asset_tags", [])),
        } for a in articles]

        self.news_coll.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(ids)

    @staticmethod
    def _format_query_results(res: Dict[str, Any]) -> List[Dict[str, Any]]:
        results = []
        if res and res.get("documents") and len(res["documents"]) > 0:
            docs = res["documents"][0]
            metas = res["metadatas"][0] if res.get("metadatas") else [{}] * len(docs)
            distances = res["distances"][0] if res.get("distances") else [0.0] * len(docs)
            for doc, meta, dist in zip(docs, metas, distances):
                results.append({
                    "document": doc,
                    "metadata": meta,
                    "relevance_score": float(1.0 / (1.0 + max(0.0, dist))),
                })
        return results

    def _safe_query(self, collection, query: str, top_k: int) -> List[Dict[str, Any]]:
        count = collection.count()
        if count == 0:
            return []
        res = collection.query(query_texts=[query], n_results=min(top_k, count))
        return self._format_query_results(res)

    def search_events(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Semantic search for historical events matching a user query or scenario."""
        return self._safe_query(self.events_coll, query, top_k)

    def search_news(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Semantic search for recent financial news articles matching a query."""
        return self._safe_query(self.news_coll, query, top_k)

    def search_candle_knowledge(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Semantic search across 30-year DB candle summaries and crisis outcomes."""
        return self._safe_query(self.candles_coll, query, top_k)

    def search_finance_kb(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        """Semantic search across trading, finance, and indicator education docs."""
        return self._safe_query(self.finance_kb_coll, query, top_k)
