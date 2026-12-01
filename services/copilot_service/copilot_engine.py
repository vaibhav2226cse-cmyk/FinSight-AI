"""
Master FinSight AI Copilot Service (30-Year DB + Live Market RAG Chatbot).

Integrates:
  - QueryRouter (entity, year, crisis, intent, and trading-domain classification)
  - CandleKnowledgeEngine (30+ years of DB candle bars across 19 markets + 13 historical crises)
  - FinancialVectorStore (ChromaDB vectors for crises, 30Y candle digests, and trading KB)
  - ContextBuilder (multi-source quantitative + live Page 1 Critical % context)
  - GeminiCopilotClient (Gemini API online or question-aware 30Y local quant synthesis)
"""

from typing import Dict, Any, List, Optional
import logging

from services.data_ingestion.storage.db import DEFAULT_DB_PATH, StorageEngine
from services.copilot_service.rag.vector_store import FinancialVectorStore
from services.copilot_service.rag.router import QueryRouter
from services.copilot_service.rag.context_builder import ContextBuilder
from services.copilot_service.rag.candle_knowledge import CandleKnowledgeEngine
from services.copilot_service.rag.finance_kb import TRADING_FINANCE_KB
from services.copilot_service.llm.gemini_client import GeminiCopilotClient
from services.ml_engine.serving.model_registry import ModelRegistryService

logger = logging.getLogger("finsight.copilot_engine")


class FinSightCopilot:
    """
    Unified AI Trading & Markets Copilot trained on 30 years of candle data in DuckDB.
    """

    def __init__(
        self,
        storage: Optional[StorageEngine] = None,
        vector_store: Optional[FinancialVectorStore] = None,
        model_registry: Optional[ModelRegistryService] = None,
        gemini_api_key: Optional[str] = None,
        candle_knowledge: Optional[CandleKnowledgeEngine] = None,
        db_path: str = DEFAULT_DB_PATH,
    ):
        self.storage = storage
        self.db_path = db_path
        self.vector_store = vector_store or FinancialVectorStore()
        self.model_registry = model_registry or ModelRegistryService()
        self.candle_knowledge = candle_knowledge or CandleKnowledgeEngine(
            db_path=self.db_path, storage=self.storage
        )
        self.context_builder = ContextBuilder(
            storage=self.storage,
            vector_store=self.vector_store,
            model_registry=self.model_registry,
            candle_knowledge=self.candle_knowledge,
            db_path=self.db_path,
        )
        self.llm_client = GeminiCopilotClient(api_key=gemini_api_key)

        self._ensure_vector_store_seeded(force=False)

    def _ensure_vector_store_seeded(self, force: bool = False) -> None:
        """
        Seed ChromaDB collections with historical crises, 30Y candle summaries,
        and curated trading/finance knowledge if empty or on explicit refresh.
        """
        try:
            knowledge = self.candle_knowledge.get_knowledge(force_rebuild=force)
        except Exception as e:
            logger.warning(f"Could not load 30Y candle knowledge: {e}")
            knowledge = {}

        # 1. Historical events collection
        try:
            if force or self.vector_store.events_coll.count() == 0:
                if self.storage is not None:
                    events = self.storage.get_events()
                else:
                    events = [
                        {
                            "id": eid,
                            "name": cr["name"],
                            "category": cr["category"],
                            "start_date": cr["start_date"],
                            "severity": cr["severity"],
                            "description": cr.get("description", ""),
                        }
                        for eid, cr in knowledge.get("crises", {}).items()
                    ]
                if events:
                    self.vector_store.seed_historical_events(events)
        except Exception as e:
            logger.warning(f"Could not seed vector store from events: {e}")

        # 2. 30-year candle profiles & crisis outcome vectors
        try:
            if force or self.vector_store.candles_coll.count() == 0:
                docs = self.candle_knowledge.get_chroma_documents()
                if docs:
                    self.vector_store.seed_candle_knowledge(docs)
        except Exception as e:
            logger.warning(f"Could not seed 30Y candle knowledge vectors: {e}")

        # 3. Curated trading/finance concepts
        try:
            if force or self.vector_store.finance_kb_coll.count() == 0:
                self.vector_store.seed_finance_kb(TRADING_FINANCE_KB)
        except Exception as e:
            logger.warning(f"Could not seed trading/finance KB vectors: {e}")

    def rebuild_knowledge_index(self) -> Dict[str, Any]:
        """Force rebuild of the 30-year DB candle cache and vector index."""
        self._ensure_vector_store_seeded(force=True)
        return self.candle_knowledge.get_knowledge().get("summary", {})

    def query(
        self,
        question: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        live_items: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Executes complete RAG workflow for a trader/finance question.
        """
        routed = QueryRouter.route_query(question)
        context_payload = self.context_builder.assemble_context(routed, live_items=live_items)
        llm_response = self.llm_client.generate_response(
            question, context_payload, chat_history=chat_history
        )

        return {
            "query": question,
            "intent": routed["intent"],
            "detected_assets": routed["detected_assets"],
            "extracted_years": routed.get("extracted_years", []),
            "answer": llm_response["answer"],
            "sources_cited": llm_response["sources_cited"],
            "execution_mode": llm_response["mode"],
            "model_used": llm_response["model_used"],
            "fallback_reason": llm_response.get("fallback_reason"),
            "chart_bytes": llm_response.get("chart_bytes"),
            "chart_title": llm_response.get("chart_title"),
            "chart_filename": llm_response.get("chart_filename"),
            "knowledge_summary": self.candle_knowledge.get_knowledge().get("summary", {}),
        }
