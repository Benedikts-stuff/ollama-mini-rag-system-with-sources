"""PDF ingestion and the persistent Chroma index."""
from __future__ import annotations

import os
import uuid
from functools import lru_cache

# Chroma sends anonymized usage telemetry by default. Turn it off unless the user set it explicitly.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PERSIST_DIR = "./db"
FILES_DIR = "./Files"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
DELETE_BATCH_SIZE = 1000

@lru_cache(maxsize=1)
def get_embedding_function() -> HuggingFaceEmbeddings:
    """Return the sentence-transformers embedding model (loaded once per process)."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def _delete_ids(vector_db: Chroma, ids: list[str]) -> None:
    """Delete chunks by ID in batches (Chroma limits the size of a single request)."""
    for start in range(0, len(ids), DELETE_BATCH_SIZE):
        vector_db.delete(ids=ids[start:start + DELETE_BATCH_SIZE])


def create_or_update_vector_db() -> tuple[Chroma | None, str]:
    """Load all PDFs from FILES_DIR, split them into chunks and store them in PERSIST_DIR."""
    print(f"Scanning files in {FILES_DIR}...")

    loader = PyPDFDirectoryLoader(FILES_DIR)
    documents = loader.load()

    if not documents:
        return None, f"No PDFs found in {FILES_DIR}."

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, length_function=len)
    chunks = text_splitter.split_documents(documents)
    print(f"{len(chunks)} chunks created.")

    if not chunks:
        # Scanned or image-only PDFs have no text layer; Chroma rejects an empty batch.
        return None, f"No text could be extracted from the PDFs in {FILES_DIR}."

    embedding_function = get_embedding_function()

    # Replace the contents of the existing collection instead of deleting it: other Streamlit
    # sessions keep their handle to the same collection and see the new chunks. The old chunks
    # are removed only after the new ones were added, so a failed rebuild keeps the old index.
    vector_db = Chroma(persist_directory=PERSIST_DIR, embedding_function=embedding_function)
    old_ids = vector_db.get(include=[])["ids"]
    new_ids = [str(uuid.uuid4()) for _ in chunks]
    try:
        vector_db.add_documents(chunks, ids=new_ids)
    except Exception:
        _delete_ids(vector_db, new_ids)
        raise
    _delete_ids(vector_db, old_ids)

    # PyPDFDirectoryLoader returns one document per page.
    n_files = len({doc.metadata.get("source") for doc in documents})
    return vector_db, f"Indexed {len(documents)} pages from {n_files} PDF file(s) into {len(chunks)} chunks."


def load_vector_db() -> Chroma | None:
    """Open the persisted index, or return None if PERSIST_DIR does not exist."""
    if os.path.exists(PERSIST_DIR):
        embedding_function = get_embedding_function()
        vector_db = Chroma(persist_directory=PERSIST_DIR, embedding_function=embedding_function)
        return vector_db
    else:
        return None


