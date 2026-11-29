"""Tests for PDF/CSV ingestion, chunking, and hybrid BM25+TF-IDF retrieval."""

from __future__ import annotations

import unittest
from pathlib import Path

from forgeai.ingestion.loader import inspect_documents
from forgeai.retrieval.engine import HybridRetriever
from forgeai.schemas import RetrievalConfig

ROOT = Path(__file__).resolve().parent.parent
DRYDOCK_DOCS = ROOT / "demos" / "drydock_safety" / "docs"
MAKER_DOCS = ROOT / "demos" / "makerspace_quoter" / "docs"


class TestIngestionAndRetrieval(unittest.TestCase):
    def test_drydock_pdf_ingestion_and_retrieval(self) -> None:
        inv = inspect_documents(DRYDOCK_DOCS)
        self.assertEqual(inv.total_files, 3)
        self.assertTrue(inv.has_pdf)
        self.assertFalse(inv.has_csv)

        retriever = HybridRetriever(DRYDOCK_DOCS, RetrievalConfig(top_k=4, search_mode="hybrid"))
        chunks = retriever.retrieve("What is the acceptable oxygen range and fire watch duration?")
        self.assertTrue(len(chunks) >= 1)
        joined = " ".join(c.text for c in chunks)
        self.assertIn("19.5%", joined)
        self.assertTrue(any(c.source_document == "ptw_hotwork_and_confined_space.pdf" for c in chunks))

    def test_makerspace_csv_and_pdf_retrieval(self) -> None:
        inv = inspect_documents(MAKER_DOCS)
        self.assertEqual(inv.total_files, 3)
        self.assertTrue(inv.has_csv)
        self.assertTrue(inv.has_pdf)

        retriever = HybridRetriever(MAKER_DOCS, RetrievalConfig(top_k=5, search_mode="hybrid"))
        mat_chunks = retriever.retrieve("Unit cost and setup fee for CNC-ALU-31 Aluminum")
        self.assertTrue(any("CNC-ALU-31" in c.text for c in mat_chunks))

        rule_chunks = retriever.retrieve("Can toxic_fumes=Yes materials run unattended overnight?")
        self.assertTrue(
            any(c.source_document == "lab_safety_and_machine_rules.pdf" for c in rule_chunks)
        )


if __name__ == "__main__":
    unittest.main()
