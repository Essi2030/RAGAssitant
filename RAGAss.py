# Complete RAG Assistant Implementation
# Final Project: Build an AI RAG Assistant Using LangChain

# Required installations:
# pip install langchain langchain-community pypdf chromadb gradio ibm-watson-machine-learning

import importlib
import os
from typing import List, Tuple, Dict, Any, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

try:
    HuggingFaceEmbeddings = importlib.import_module(
        "langchain_huggingface"
    ).HuggingFaceEmbeddings
except ModuleNotFoundError:  # pragma: no cover - fallback for older environments
    from langchain_community.embeddings import HuggingFaceEmbeddings

import gradio as gr

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def create_embeddings(normalize_embeddings: bool = True) -> HuggingFaceEmbeddings:
    """
    Helper that instantiates HuggingFace embeddings with sensible defaults.
    Avoids deprecation warnings by centralising configuration.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": normalize_embeddings},
    )


def create_text_splitter(
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> RecursiveCharacterTextSplitter:
    """
    Consistent text splitter configuration reused across the pipeline.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )


# Reusable components for both scripted tasks and the interactive chatbot.
EMBEDDINGS = create_embeddings()
DEFAULT_TEXT_SPLITTER = create_text_splitter()

# ============================================================================
# TASK 1: Load Document Using LangChain for Different Sources
# ============================================================================
print("=" * 80)
print("TASK 1: Document Loading")
print("=" * 80)

# Initialize PDF loader
pdf_path = "Coursera CHA4SAAMP90B.pdf"  # Replace with your PDF path
loader = PyPDFLoader(pdf_path)

# Load the document
documents = loader.load()

print(f"Loaded {len(documents)} pages from PDF")
print(f"First page preview: {documents[0].page_content[:200]}...")
print("\n✓ TASK 1 COMPLETE - Take screenshot as 'pdf_loader.png'\n")


# ============================================================================
# TASK 2: Apply Text Splitting Techniques
# ============================================================================
print("=" * 80)
print("TASK 2: Text Splitting")
print("=" * 80)

# Initialize text splitter with optimized parameters
text_splitter = DEFAULT_TEXT_SPLITTER

# Split documents into chunks
chunks = text_splitter.split_documents(documents)

print(f"Split into {len(chunks)} text chunks")
print(f"First chunk preview: {chunks[0].page_content[:200]}...")
print(f"Chunk metadata: {chunks[0].metadata}")
print("\n✓ TASK 2 COMPLETE - Take screenshot as 'code_splitter.png'\n")


# ============================================================================
# TASK 3: Embed Documents
# ============================================================================
print("=" * 80)
print("TASK 3: Document Embedding")
print("=" * 80)

# Initialize embedding model
# Using HuggingFace embeddings as alternative to watsonx embeddings
embeddings = EMBEDDINGS

# Test embedding on sample text
sample_text = "This is a test document for embedding."
sample_embedding = embeddings.embed_query(sample_text)

print(f"Embedding model: {embeddings.model_name}")
print(f"Embedding dimension: {len(sample_embedding)}")
print(f"Sample embedding (first 10 values): {sample_embedding[:10]}")
print("\n✓ TASK 3 COMPLETE - Take screenshot as 'embedding.png'\n")


# ============================================================================
# TASK 4: Create and Configure Vector Database
# ============================================================================
print("=" * 80)
print("TASK 4: Vector Database Creation")
print("=" * 80)

# Create Chroma vector database
persist_directory = "chroma_db"

vectordb = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=persist_directory
)

# Persist the database
vectordb.persist()

print(f"Vector database created with {vectordb._collection.count()} documents")
print(f"Database persisted to: {persist_directory}")
print(f"Collection name: {vectordb._collection.name}")
print("\n✓ TASK 4 COMPLETE - Take screenshot as 'vectordb.png'\n")


# ============================================================================
# TASK 5: Develop a Retriever
# ============================================================================
print("=" * 80)
print("TASK 5: Retriever Development")
print("=" * 80)

# Create retriever from vector database
retriever = vectordb.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}  # Retrieve top 3 most relevant chunks
)

# Test retriever with sample query
test_query = "What is this document about?"
retrieved_docs = retriever.invoke(test_query)

print(f"Retriever configured with search_type: similarity")
print(f"Number of documents to retrieve (k): 3")
print(f"\nTest query: '{test_query}'")
print(f"Retrieved {len(retrieved_docs)} relevant documents")
for i, doc in enumerate(retrieved_docs, 1):
    print(f"\nDocument {i}: {doc.page_content[:150]}...")
print("\n✓ TASK 5 COMPLETE - Take screenshot as 'retriever.png'\n")


# ============================================================================
# TASK 6: Build an Interactive RAG Chatbot
# ============================================================================
print("=" * 80)
print("TASK 6: RAG Chatbot Construction")
print("=" * 80)


def _resolve_file_path(file_obj: Any) -> str:
    """
    Normalise file inputs from Gradio (UploadedFile) or raw string paths.
    """
    if isinstance(file_obj, str):
        return file_obj
    if hasattr(file_obj, "name"):
        return file_obj.name
    raise ValueError("Unsupported file type received. Please upload a PDF file.")


def prepare_retriever_from_pdfs(
    pdf_files: List[Any],
) -> Tuple[Any, Dict[str, int], List[Dict[str, Any]]]:
    """
    Build a vector store retriever from uploaded PDF files.
    Returns the retriever plus useful ingestion statistics for UI feedback.
    """
    if not pdf_files:
        raise ValueError("No PDF files provided.")

    documents = []
    page_total = 0
    chunk_total = 0
    per_file_summaries: List[Dict[str, Any]] = []
    text_splitter = create_text_splitter()

    all_chunks = []
    for file_obj in pdf_files:
        path = _resolve_file_path(file_obj)
        loader = PyPDFLoader(path)
        file_documents = loader.load()
        documents.extend(file_documents)
        page_total += len(file_documents)
        file_chunks = text_splitter.split_documents(file_documents)
        all_chunks.extend(file_chunks)
        chunk_total += len(file_chunks)
        per_file_summaries.append(
            {
                "File": os.path.basename(path),
                "Pages": len(file_documents),
                "Chunks": len(file_chunks),
            }
        )

    vectordb = Chroma.from_documents(all_chunks, EMBEDDINGS)
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    stats = {
        "file_count": len(pdf_files),
        "page_count": page_total,
        "chunk_count": chunk_total,
    }
    return retriever, stats, per_file_summaries


def format_retrieval_answer(question: str, docs: List[Any]) -> str:
    """
    Assemble a human-readable answer from retrieved document chunks.
    """
    if not docs:
        return "I couldn't find anything relevant. Try rephrasing your question."

    snippets = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown source")
        snippet = " ".join(doc.page_content.split())
        if len(snippet) > 400:
            snippet = snippet[:400].rstrip() + "..."

        snippets.append(
            f"{idx}. Source: {source}\n   Excerpt: {snippet}"
        )

    joined_snippets = "\n\n".join(snippets)
    return (
        "Here is what I found:\n\n"
        f"{joined_snippets}\n\n"
        "Follow-up questions can help me narrow things down further."
    )


def _build_stats_markdown(stats: Dict[str, int]) -> str:
    """
    Render a small markdown summary for the dashboard.
    """
    return (
        "**Knowledge Base Summary**  \n"
        f"- Files loaded: {stats['file_count']}  \n"
        f"- Total pages: {stats['page_count']}  \n"
        f"- Text chunks indexed: {stats['chunk_count']}"
    )


def ingest_pdfs(
    pdf_files: List[Any],
) -> Tuple[str, str, List[Dict[str, Any]], Optional[Any]]:
    """
    Handle PDF uploads from the UI and initialise a retriever.
    """
    if not pdf_files:
        return (
            "Please upload at least one PDF to activate the chatbot.",
            "_No PDFs ingested yet._",
            [],
            None,
        )

    try:
        retriever, stats, summaries = prepare_retriever_from_pdfs(pdf_files)
        status = (
            f"Loaded {stats['file_count']} PDF(s) "
            f"covering {stats['page_count']} page(s). "
            f"Generated {stats['chunk_count']} chunks for retrieval."
        )
        stats_md = _build_stats_markdown(stats)
        return status, stats_md, summaries, retriever
    except Exception as exc:  # pragma: no cover - user feedback path
        return f"Error while processing PDFs: {exc}", "_Ingestion failed._", [], None


def chat_with_rag(message: str, history: List[Tuple[str, str]], retriever: Any) -> str:
    """
    Respond to chat messages using the prepared retriever.
    """
    if retriever is None:
        return "Upload PDF files first so I can build a knowledge base."

    docs = retriever.invoke(message)
    return format_retrieval_answer(message, docs)


with gr.Blocks(title="AI RAG Assistant Dashboard") as rag_chatbot:
    gr.Markdown(
        "## 🤖 AI RAG Assistant Dashboard\n"
        "Upload your PDFs, monitor ingestion stats, and chat with the knowledge base "
        "without leaving this page."
    )

    retriever_state = gr.State(value=None)

    with gr.Row():
        with gr.Column(scale=1, min_width=350):
            gr.Markdown("### Document Control Panel")
            pdf_input = gr.File(
                label="Upload PDF documents",
                file_types=[".pdf"],
                file_count="multiple",
            )
            status_display = gr.Markdown(
                "Waiting for PDF uploads...",
                label="Ingestion Status",
            )
            stats_display = gr.Markdown(
                "_No PDFs ingested yet._",
                label="Summary",
            )
            file_table = gr.Dataframe(
                headers=["File", "Pages", "Chunks"],
                datatype=["str", "number", "number"],
                value=[],
                interactive=False,
                label="Document Breakdown",
            )
        with gr.Column(scale=2):
            gr.Markdown("### Ask Your Questions")
            chat = gr.ChatInterface(
                fn=chat_with_rag,
                additional_inputs=[retriever_state],
                title="Conversational Retrieval",
                description="Once your PDFs are ingested, start chatting to retrieve answers.",
            )

    pdf_input.upload(
        fn=ingest_pdfs,
        inputs=pdf_input,
        outputs=[status_display, stats_display, file_table, retriever_state],
    )

print("RAG chatbot interface created successfully!")
print("\nTo launch the interface, run:")
print("rag_chatbot.launch(share=True)")
print("\n✓ TASK 6 COMPLETE - Launch interface and take screenshot as 'QA_bot.png'\n")

# Uncomment the line below to launch the chatbot directly
# rag_chatbot.launch(share=True)

print("=" * 80)
print("ALL TASKS COMPLETED!")
print("=" * 80)
print("\nNext Steps:")
print("1. Take screenshots of each task's code output")
print("2. Launch the Gradio chatbot: rag_chatbot.launch(share=True)")
print("3. Upload the provided PDF(s)")
print("4. Ask: 'What is this paper talking about?' in the chat window")
print("5. Take screenshot of the interface with results")
print("6. Save screenshots with correct filenames:")
print("   - pdf_loader.png")
print("   - code_splitter.png")
print("   - embedding.png")
print("   - vectordb.png")
print("   - retriever.png")
print("   - QA_bot.png")
print("\nGood luck with your project submission!")