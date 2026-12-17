# open-source-ollama

## Learn RAG with Ollama

This repository includes a small command-line Retrieval-Augmented Generation (RAG) app. It searches your local notes for relevant text, then asks a local Ollama model to answer using that text.

### The RAG flow

1. **Load** `.txt` and `.md` files from `rag_documents/`.
2. **Split** each document into smaller, overlapping chunks.
3. **Embed and index** the chunks in an in-memory Chroma vector store.
4. **Retrieve** the three chunks most similar to your question.
5. **Generate** an answer with Ollama, using the retrieved chunks as context.

The sample file in `rag_documents/` is there so you can run the app immediately after installing the models. Add your own text or Markdown notes there to experiment.

### Run it

Install [Ollama](https://ollama.com/) and make sure its service is running. Then download one chat model and one embedding model:

```text
ollama pull llama3.2
ollama pull nomic-embed-text
```

Create and activate a Python environment, then install this project's dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS, use `python3 -m venv .venv` and `source .venv/bin/activate` instead.

Run the app from the repository root:

```text
python rag_app.py
```

Ask questions about the sample notes, then type `exit` to stop. If your Ollama models have different names, set `RAG_CHAT_MODEL` or `RAG_EMBED_MODEL` before starting the app.

The vector store is intentionally in memory for this first example: each run re-reads and re-embeds the notes. This keeps the indexing and retrieval steps visible and avoids platform-specific database files.
