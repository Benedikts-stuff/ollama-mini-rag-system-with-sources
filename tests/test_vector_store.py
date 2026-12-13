import contextlib
import io
import unittest
from unittest import mock

from tests.helpers import DeterministicFakeEmbedding, OfflineTestCase, vector_store, write_pdf


class VectorStoreTest(OfflineTestCase):
    def test_load_returns_none_without_index(self):
        self.assertIsNone(vector_store.load_vector_db())

    def test_build_indexes_every_pdf_page(self):
        db, _ = self.build_index()
        data = db.get()
        pages = sorted((m["source"].replace("\\", "/").split("/")[-1], m["page"]) for m in data["metadatas"])
        self.assertEqual(pages, [("solar_report.pdf", 0), ("solar_report.pdf", 1), ("wind_report.pdf", 0)])
        self.assertTrue(any("42 GWh" in d for d in data["documents"]))

    def test_success_message_counts_files_pages_and_chunks(self):
        _, msg = self.build_index()
        self.assertEqual(msg, "Indexed 3 pages from 2 PDF file(s) into 3 chunks.")

    def test_index_is_reloaded_from_disk(self):
        self.build_index()
        db = vector_store.load_vector_db()
        self.assertIsNotNone(db)
        self.assertEqual(len(db.get()["ids"]), 3)

    def test_rebuild_replaces_instead_of_duplicating_chunks(self):
        self.build_index()
        db, _ = self.build_index()
        self.assertEqual(len(db.get()["ids"]), 3)
        self.assertEqual(len(vector_store.load_vector_db().get()["ids"]), 3)
        top = db.as_retriever(search_kwargs={"k": 5}).invoke("How much energy did the solar plant produce?")
        keys = [(d.metadata["source"], d.metadata["page"]) for d in top]
        self.assertEqual(len(keys), len(set(keys)))

    def test_rebuild_drops_chunks_of_removed_pdfs(self):
        self.build_index()
        (self.files_dir / "wind_report.pdf").unlink()
        db, _ = self.build_index()
        sources = {m["source"].replace("\\", "/").split("/")[-1] for m in db.get()["metadatas"]}
        self.assertEqual(sources, {"solar_report.pdf"})

    def test_rebuild_keeps_handles_of_other_sessions_working(self):
        self.build_index()
        other_session = vector_store.load_vector_db()  # e.g. a second browser tab
        (self.files_dir / "wind_report.pdf").unlink()
        self.build_index()
        # The other session's handle must see the new index instead of a deleted collection.
        sources = {m["source"].replace("\\", "/").split("/")[-1] for m in other_session.get()["metadatas"]}
        self.assertEqual(sources, {"solar_report.pdf"})
        self.assertEqual(len(other_session.similarity_search("solar", k=5)), 2)

    def test_failed_rebuild_leaves_the_index_on_disk_untouched(self):
        self.build_index()
        failing = DeterministicFakeEmbedding(size=64)
        with mock.patch.object(vector_store, "get_embedding_function", lambda: failing), \
                mock.patch.object(type(failing), "embed_documents", side_effect=RuntimeError("embedding failed")):
            with self.assertRaises(RuntimeError):
                self.build_index()
        db = vector_store.load_vector_db()
        self.assertEqual(len(db.get()["ids"]), 3)

    def build_and_capture_stdout(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            vector_store.create_or_update_vector_db()
        return out.getvalue()

    def test_indexing_log_does_not_contain_document_text(self):
        stdout = self.build_and_capture_stdout()
        self.assertNotIn("Panel efficiency", stdout)
        self.assertNotIn("page_content", stdout)
        self.assertIn("3 chunks", stdout)

    def test_scan_message_names_the_pdf_folder(self):
        first_line = self.build_and_capture_stdout().splitlines()[0]
        self.assertEqual(first_line, f"Scanning files in {vector_store.FILES_DIR}...")

    def test_build_without_pdfs_returns_none(self):
        for pdf in self.files_dir.glob("*.pdf"):
            pdf.unlink()
        db, msg = self.build_index()
        self.assertIsNone(db)
        self.assertIn(vector_store.FILES_DIR, msg)

    def test_pdfs_without_text_return_a_message_and_keep_the_index(self):
        self.build_index()
        for pdf in self.files_dir.glob("*.pdf"):
            pdf.unlink()
        write_pdf(self.files_dir / "scan.pdf", [""])  # e.g. a scanned, image-only PDF
        db, msg = self.build_index()  # used to raise ValueError from Chroma
        self.assertIsNone(db)
        self.assertEqual(msg, f"No text could be extracted from the PDFs in {vector_store.FILES_DIR}.")
        self.assertEqual(len(vector_store.load_vector_db().get()["ids"]), 3)


class EmbeddingCacheTest(unittest.TestCase):
    def test_embedding_model_is_created_once(self):
        vector_store.get_embedding_function.cache_clear()
        self.addCleanup(vector_store.get_embedding_function.cache_clear)
        with mock.patch.object(vector_store, "HuggingFaceEmbeddings") as hf:
            first = vector_store.get_embedding_function()
            second = vector_store.get_embedding_function()
        self.assertIs(first, second)
        hf.assert_called_once_with(model_name="all-MiniLM-L6-v2")


if __name__ == "__main__":
    unittest.main()
