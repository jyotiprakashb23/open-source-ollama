import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from langchain_core.documents import Document

from rag_app import answer_question, load_documents, split_documents


class RagAppTests(unittest.TestCase):
    def test_load_documents_keeps_relative_source_and_skips_other_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "notes.md").write_text("RAG uses retrieval.", encoding="utf-8")
            (directory / "empty.txt").write_text("  ", encoding="utf-8")
            (directory / "ignore.py").write_text("print('not a document')", encoding="utf-8")

            documents = load_documents(directory)

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].page_content, "RAG uses retrieval.")
        self.assertEqual(documents[0].metadata["source"], "notes.md")

    def test_split_documents_preserves_source_metadata(self) -> None:
        source = Document(
            page_content="A useful sentence. " * 60,
            metadata={"source": "guide.txt"},
        )

        chunks = split_documents([source])

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.metadata["source"] == "guide.txt" for chunk in chunks))

    def test_answer_uses_retrieved_context_and_returns_unique_sources(self) -> None:
        vector_store = Mock()
        vector_store.similarity_search.return_value = [
            Document(page_content="RAG retrieves relevant chunks.", metadata={"source": "guide.txt"}),
            Document(page_content="Then the model uses that context.", metadata={"source": "guide.txt"}),
        ]
        chat_model = Mock()
        chat_model.invoke.return_value = SimpleNamespace(content="It retrieves chunks.")

        answer, sources = answer_question("What does RAG retrieve?", vector_store, chat_model)

        self.assertEqual(answer, "It retrieves chunks.")
        self.assertEqual(sources, ["guide.txt"])
        vector_store.similarity_search.assert_called_once_with(
            "What does RAG retrieve?", k=3
        )
        prompt = chat_model.invoke.call_args.args[0]
        self.assertIn("RAG retrieves relevant chunks.", prompt)
        self.assertIn("say you do not know", prompt)


if __name__ == "__main__":
    unittest.main()
