import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from services.pdf_ingestion import IngestionResult, ingest_pdf


class IngestionTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "example.pdf"
        self.path.touch()
        self.extract = self.enterContext(patch("services.pdf_service.extract_pdf"))
        self.extract.return_value = [
            dict(document_id="abc", filename=self.path.name, page_number=1,
                 text="# Introduction\nExample text")
        ]
        self.embed = self.enterContext(
            patch("services.embedding_services.generate_chunk_embeddings")
        )
        self.embed.return_value = [[1.0, 0.0]]
        self.store = self.enterContext(patch("data.vector_store.store_chunks"))

    def test_indexes_chunks_with_matching_vectors(self):
        result = ingest_pdf(self.path)
        self.assertEqual(result, IngestionResult("abc", self.path.name, 1, 1))
        chunks = self.embed.call_args.args[0]
        self.assertEqual(chunks[0]["section"], "Introduction")
        self.assertEqual(chunks[0]["text"], "Example text")
        self.store.assert_called_once_with(chunks, self.embed.return_value)

    def test_empty_text_skips_embedding_and_storage(self):
        self.extract.return_value[0]["text"] = " "
        with self.assertRaisesRegex(ValueError, "no indexable text"):
            ingest_pdf(self.path)
        self.embed.assert_not_called()
        self.store.assert_not_called()

    def test_storage_error_reaches_caller(self):
        self.store.side_effect = RuntimeError("Write failed")
        with self.assertRaisesRegex(RuntimeError, "Write failed"):
            ingest_pdf(self.path)
