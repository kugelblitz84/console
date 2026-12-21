import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import chromadb
from langchain_core.runnables import RunnableLambda

from LLM_client.dto import RAGResponse
from services.pdf_ingestion import ingest_pdf
from services.pdf_qa import ask_question, build_sources


class QuestionTests(unittest.TestCase):
    def setUp(self):
        client = chromadb.EphemeralClient()
        collection = client.create_collection(str(uuid4()), embedding_function=None)
        self.addCleanup(client.delete_collection, collection.name)
        self.enterContext(patch("data.vector_store.get_collection", return_value=collection))

    def test_empty_index(self):
        with self.assertRaisesRegex(ValueError, "Add a PDF"):
            ask_question("What color?")

    def test_query_ingested_pdf(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "example.pdf"
        path.touch()
        pages = [dict(document_id="abc", filename=path.name, page_number=2,
                      text="# Colors\nThe sky is blue.")]
        with patch("services.pdf_service.extract_pdf", return_value=pages), patch(
            "services.embedding_services.generate_embeddings", return_value=[[1., 0.]]
        ):
            result = ingest_pdf(path)

            def reply(prompt):
                self.assertIn("The sky is blue.", prompt.to_string())
                self.assertIn("What color?", prompt.to_string())
                return RAGResponse(answer="Blue", evidence_found=True,
                                   source_ids=["S1", "S99", "S1"])

            with patch("LLM_client.services.get_rag_model", return_value=RunnableLambda(reply)):
                response, refs = ask_question("What color?", result.document_id)
                self.assertEqual(response.source_ids, ["S1"])
                self.assertEqual(refs, {"S1": "example.pdf, page 2, Colors"})
                missing, refs = ask_question("What color?", "other")
                self.assertFalse(missing.evidence_found)
                self.assertEqual(refs, {})

    def test_merge_overlap(self):
        meta = dict(document_id="abc", filename="a.pdf", page_number=1, section="")
        hit = dict(meta, chunk_index=1, chunk_id="abc_1", text="shared text ends")
        neighbor = dict(meta, chunk_index=0, chunk_id="abc_0", text="Some shared text")
        self.assertEqual(build_sources([hit], [neighbor])["S1"][1], "Some shared text ends")
