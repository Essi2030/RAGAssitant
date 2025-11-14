<p align="center">
  <img src="https://img.icons8.com/?size=200&id=VLK2E7aH0n4Q&format=png" alt="RAG Assistant Icon" width="120" />
</p>

## RAGAss: Retrieval-Augmented Generation Assistant

> Written by Dr. Ehsan Zafari (Experienced AI & MlOps Engineer)

RAGAss is a simple, production-ready Retrieval-Augmented Generation (RAG) chatbot that answers questions grounded in one or more PDFs you provide. It builds a vector index over your documents, retrieves the most relevant chunks for each user query, and generates grounded answers via an LLM, all wrapped in a convenient web UI.

### Key Features
- Grounded answers from your own PDFs
- Automatic chunking and embedding of text
- Vector search over your document corpus
- Web UI for interactive chat (one-click shareable link)
- Easy configuration for your local paths and models

### At a Glance
- Main script: `RAGAss.py`
- Editable PDF path: `pdf_path` (see line with comment “Replace with your PDF path”)
- Typical launch: `rag_chatbot.launch(share=True)` (Gradio-style)

---

## Architecture Overview
1. Load PDF(s) and extract text.
2. Split text into overlapping chunks optimized for retrieval.
3. Embed chunks with a sentence-embedding model.
4. Store embeddings in a vector store (e.g., FAISS/Chroma).
5. For each user query:
   - Embed the query
   - Retrieve top-k similar chunks
   - Construct a grounded prompt
   - Generate the answer via an LLM
6. Serve a chat UI for iterative Q&A.

---

## Requirements
- Python 3.9+ (3.10+ recommended)
- Windows, macOS, or Linux

### Suggested Python Packages
Install the following (adapt if your `RAGAss.py` uses variants):
```bash
pip install -U \
  gradio \
  pypdf \
  sentence-transformers \
  faiss-cpu \
  chromadb \
  langchain \
  langchain-community \
  python-dotenv \
  tqdm
```

Notes:
- If you use OpenAI or other hosted LLMs, also install the respective SDK (e.g., `openai`) and set API keys.
- If you prefer local models, install `transformers` and a compatible runtime (`accelerate`, `onnxruntime`, etc.) depending on your setup.

---

## Quick Start

### 1) Clone or copy the project
Place `RAGAss.py` and your PDFs in the same folder (or adjust paths accordingly).

### 2) Point to your PDF
Open `RAGAss.py` and set the `pdf_path` to your file:
```python
pdf_path = "Coursera CHA4SAAMP90B.pdf"  # Replace with your PDF path
```
You can also change this to an absolute path or a list of paths if supported.

### 3) Build and launch the app
From the project directory:
```bash
python -c "from RAGAss import rag_chatbot; rag_chatbot.launch(share=True)"
```

PowerShell users: don’t type Python import lines directly into PowerShell. Always invoke them via `python -c "..."` or start an interactive Python prompt first:
```powershell
python
>>> from RAGAss import rag_chatbot
>>> rag_chatbot.launch(share=True)
```

When the app starts, it will print a local URL and a share URL (if `share=True` is enabled). Open the URL in your browser and start chatting.

---

## Configuration
- pdf_path: Path to the PDF you want indexed. Supports relative or absolute paths. For multiple PDFs, adapt the code to iterate or pass a list if implemented.
- Embeddings: Swap `sentence-transformers` model names to balance speed vs. quality (e.g., `all-MiniLM-L6-v2` for speed, `multi-qa-mpnet-base-dot-v1` for quality).
- Vector store: Choose FAISS (fast, local, in-memory or disk) or Chroma (local persistent DB). Ensure you persist to disk if you want to reuse the index.
- Retrieval: Adjust `top_k` (number of retrieved chunks), chunk size, and overlap for your document size and query patterns.
- LLM: Use OpenAI, Azure OpenAI, or a local model via `transformers`. Provide the right API keys or model paths.
- UI: `rag_chatbot.launch(...)` accepts options like `share=True` for a public link, `server_port=xxxx`, etc., depending on the UI library.

---

## Typical Workflow
1. Update `pdf_path`.
2. Run the app (first run may build an index; subsequent runs can reuse it if persisted).
3. Ask domain questions. If answers are vague, refine chunk size/overlap, try a stronger embedding model, or increase `top_k`.
4. Optionally add more PDFs and rebuild or update the index.

---

## Troubleshooting
- PowerShell “from is not supported”:
  - Cause: Running Python import syntax in PowerShell.
  - Fix: Use `python -c "..."` or launch the Python REPL first.

- ImportError or ModuleNotFoundError:
  - Ensure you installed requirements into the environment you are using: `python -m pip install ...`.
  - Verify the working directory is the project root so `RAGAss.py` is importable.

- File not found for `pdf_path`:
  - Use absolute paths or ensure the PDF is in the same directory as `RAGAss.py`.
  - Watch for spaces in Windows paths; wrap them in quotes.

- Poor retrieval quality:
  - Increase chunk size/overlap slightly (e.g., 500–1000 tokens with 10–20% overlap).
  - Increase `top_k` from 3 to 5–10.
  - Try a stronger embedding model (mpnet family, e5 family, or `bge` models).

- Slow or expensive generation:
  - Use a smaller/faster embedding model (`all-MiniLM-L6-v2`) and a smaller LLM.
  - Cache the vector index to disk and reuse it.

---

## Security and Privacy
- Your documents may contain sensitive data. Keep vector stores and logs in secure locations.
- When using hosted LLMs, data may leave your environment; review provider data policies.
- Consider redaction or differential privacy techniques for highly sensitive content.

---

## Project Structure
- `RAGAss.py` — main entrypoint; loads documents, builds the index, serves the chat UI.
- `__pycache__/` — Python bytecode cache (safe to ignore).
- `README.md` — this file.

You can organize your repo further by splitting components into dedicated modules (e.g., `ingestion.py`, `retrieval.py`, `ui.py`) if the project grows.

---

## License
MIT — see `LICENSE` if included, or add one of your choice.

---

## Acknowledgments
- Sentence-Transformers team for embedding models
- FAISS/Chroma for vector search
- Gradio for the easy web UI


