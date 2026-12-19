"""A simple RAG implementation"""
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv


 
load_dotenv()
# ----- Settings ------
PROJECT_ROOT =Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "rag_documents"

CHUNK_SIZE = 150
CHUNK_OVERLAP = 40 
RESULTS_COUNT = 3
EMBEDDING_MODEL = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")

#----- Functions ------

#  --------------------- Load docuements function --------------------------
def load_documents_from_directory(directory: Path) -> list[Document]:
    """Read every non-empty .txt and .md file in a folder """
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory {directory} does not exist.")

    documents : list[Document] = []

    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in [".txt", ".md"]:
            continue

        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={"source": path.relative_to(directory).as_posix()},
            )
        )

        if not documents:
            raise ValueError(f"No valid documents found in directory {directory}.")

    return documents

# ----------------------splitter function ------------------------------

def split_documents(documents: list[Document]) -> list[Document]:
    """Cut documents into small, overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)

# ----------------------vector function ------------------------------
def create_vector_store(chunks: list[Document]) -> Chroma:
    """Embed every chunk and store it in an in-memory Chroma collection."""
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="rag_graph",
    )

if __name__ == "__main__":
    docs = load_documents_from_directory(DOCUMENTS_DIR)
    chunks = split_documents(docs)
    store = create_vector_store(chunks)
    print(f"Indexed {len(docs)} document(s) into {len(chunks)} chunk(s).")

    # 1. Peek at what an embedding looks like
    vector = OllamaEmbeddings(model=EMBEDDING_MODEL).embed_query("Where did Jyoti study?")
    print(f"\nAn embedding has {len(vector)} numbers. First five: {vector[:5]}")

    # 2. Try a similarity search
    question = "Where did Jyoti study?"
    matches = store.similarity_search(question, k=RESULTS_COUNT)
    print(f"\nTop {len(matches)} chunks for: {question!r}")
    for i, match in enumerate(matches, start=1):
        print(f"\n--- match {i} | source: {match.metadata['source']} ---")
        print(match.page_content)