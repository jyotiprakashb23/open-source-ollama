import os
from pathlib import Path

"""A small, local RAG demo using Ollama and Chroma."""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parent
DOCUMENTS_DIR = PROJECT_ROOT / "rag_documents"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
RESULTS_COUNT = 3


def load_documents(directory: Path) -> list[Document]:
    """Load non-empty text and Markdown files, keeping their relative paths."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Document folder does not exist: {directory}")

    documents: list[Document] = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in {".txt", ".md"} or not path.is_file():
            continue

        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": path.relative_to(directory).as_posix()},
                )
            )

    if not documents:
        raise ValueError(f"No non-empty .txt or .md files found in {directory}")

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Split source documents into overlapping chunks for retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)


def create_vector_store(
    chunks: list[Document], embedding_model: str
) -> Chroma:
    """Embed the chunks and add them to an in-memory Chroma collection."""
    embeddings = OllamaEmbeddings(model=embedding_model)
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="practice_rag",
    )


def answer_question(
    question: str,
    vector_store: VectorStore,
    chat_model: BaseChatModel,
) -> tuple[str, list[str]]:
    """Retrieve relevant chunks and ask the model to answer from their context."""
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    matches = vector_store.similarity_search(question, k=RESULTS_COUNT)

    for index, document in enumerate(matches, start=1):
        source = document.metadata.get("source", "unknown")
        print(f"\n--- Retrieved chunk {index} | source: {source} ---")
        print(document.page_content)

    if not matches:
        return "I couldn't find relevant information in the documents.", []

    context = "\n\n".join(
        f"Source: {document.metadata.get('source', 'unknown')}\n"
        f"{document.page_content}"
        for document in matches
    )
    prompt = (
        "Answer the question using only the context below. "
        "If the context does not contain the answer, say you do not know. "
        "Do not invent facts.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    response = chat_model.invoke(prompt)
    sources = list(dict.fromkeys(
        document.metadata.get("source", "unknown") for document in matches
    ))
    return str(response.content), sources


def main() -> None:
    chat_model_name = os.getenv("RAG_CHAT_MODEL", "llama3.2")
    embedding_model_name = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")

    documents = load_documents(DOCUMENTS_DIR)
    chunks = split_documents(documents)
    vector_store = create_vector_store(chunks, embedding_model_name)
    chat_model = ChatOllama(model=chat_model_name, temperature=0)

    print(
        f"Indexed {len(documents)} document(s) into {len(chunks)} chunk(s). "
        "Ask a question, or type 'exit' to quit."
    )

    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        answer, sources = answer_question(question, vector_store, chat_model)
        print(f"\nAnswer: {answer}")
        if sources:
            print("Sources: " + ", ".join(sources))


if __name__ == "__main__":
    main()
