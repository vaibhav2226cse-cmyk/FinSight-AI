"""
Unit & Integration Tests for AI Copilot & RAG Engine (Phase 2).
Tests QueryRouter, FinancialVectorStore (ChromaDB), ContextBuilder, and FinSightCopilot.
"""

import unittest
from services.data_ingestion.storage.db import StorageEngine
from services.copilot_service.rag.router import QueryRouter
from services.copilot_service.rag.vector_store import FinancialVectorStore
from services.copilot_service.rag.context_builder import ContextBuilder
from services.copilot_service.copilot_engine import FinSightCopilot


class TestCopilotEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.storage = StorageEngine("D:/Freelance/data/storage/finsight.duckdb")
        cls.vector_store = FinancialVectorStore()
        cls.copilot = FinSightCopilot(storage=cls.storage, vector_store=cls.vector_store)

    @classmethod
    def tearDownClass(cls):
        cls.storage.close()

    def test_query_router_intent_and_entity_detection(self):
        """Test query router classifies intents and maps asset tickers accurately."""
        q1 = "What is happening in Nifty today and why is it falling?"
        r1 = QueryRouter.route_query(q1)
        self.assertEqual(r1["intent"], "MARKET_STATUS")
        self.assertIn("asset_nifty50", r1["detected_assets"])

        q2 = "Compare the current selloff to the 2008 GFC and COVID-19 crash"
        r2 = QueryRouter.route_query(q2)
        self.assertEqual(r2["intent"], "HISTORICAL_COMPARE")

        q3 = "What is the 5-day prediction and forecast for Bitcoin?"
        r3 = QueryRouter.route_query(q3)
        self.assertEqual(r3["intent"], "PREDICTION_SCENARIO")
        self.assertIn("asset_btc", r3["detected_assets"])

        q4 = "Calculate VaR, Sharpe ratio and drawdown for S&P 500"
        r4 = QueryRouter.route_query(q4)
        self.assertEqual(r4["intent"], "QUANT_RISK")
        self.assertIn("asset_sp500", r4["detected_assets"])

    def test_vector_store_seed_and_search(self):
        """Test seeding and semantic search in ChromaDB."""
        events = self.storage.get_events()
        seeded_count = self.vector_store.seed_historical_events(events)
        self.assertGreater(seeded_count, 5)

        hits = self.vector_store.search_events("banking crisis collapse", top_k=2)
        self.assertGreater(len(hits), 0)
        self.assertIn("document", hits[0])
        self.assertIn("relevance_score", hits[0])

    def test_context_builder(self):
        """Test context assembly with source citations."""
        builder = ContextBuilder(self.storage, self.vector_store)
        routed = QueryRouter.route_query("What is the technical and risk status of Gold?")
        payload = builder.assemble_context(routed)

        self.assertIn("context_text", payload)
        self.assertIn("sources_cited", payload)
        self.assertGreater(len(payload["sources_cited"]), 0)
        self.assertIn("Gold", payload["context_text"])

    def test_copilot_end_to_end_query(self):
        """Test complete copilot query execution."""
        res = self.copilot.query("How did COVID-19 impact Nifty and global markets?")
        self.assertIn("query", res)
        self.assertIn("answer", res)
        self.assertIn("sources_cited", res)
        self.assertIn("execution_mode", res)
        self.assertGreater(len(res["answer"]), 100)


if __name__ == "__main__":
    unittest.main()
