"""
ingest.py
=========
Build the knowledge base for the RAG chatbot.

What this script does, step by step:
  1. Read every PDF file in the `documents/` folder.
  2. Extract the text from those PDFs.
  3. Split the text into smaller, overlapping chunks.
  4. Turn each chunk into an embedding (a numeric vector) using a free
     HuggingFace model.
  5. Store all the embeddings in a local FAISS index saved to `vector_store/`.

Run it once at the start, and again whenever you add or change PDFs:

    python ingest.py
"""

import os

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# --- Configuration -----------------------------------------------------------
DOCUMENTS_DIR = "documents"          # folder that holds your PDF files
VECTOR_STORE_DIR = "vector_store"    # folder where the FAISS index is saved

# A small, free, fast embedding model from HuggingFace. The first run will
# download it automatically (~90 MB); after that it is cached locally.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# How big each text chunk is, and how much neighbouring chunks overlap.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def build_vector_store() -> None:
    """Read PDFs, chunk them, embed them, and save a FAISS index."""

    # 1. Load every PDF from the documents folder (one document per page).
    print(f"Loading PDFs from '{DOCUMENTS_DIR}/' ...")
    loader = PyPDFDirectoryLoader(DOCUMENTS_DIR)
    documents = loader.load()

    if not documents:
        print(
            "No PDF text was found. "
            f"Add some .pdf files to the '{DOCUMENTS_DIR}/' folder and run this again."
        )
        return

    print(f"  -> Loaded {len(documents)} page(s) of text.")

    # 2. Split the long text into smaller, overlapping chunks. Overlap keeps
    #    sentences that sit on a chunk boundary from being cut in half.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"  -> Split into {len(chunks)} chunk(s).")

    # 3. Create the embedding model (downloads on first run).
    print(f"Loading embedding model '{EMBEDDING_MODEL}' ...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # 4. Embed all chunks and build the FAISS index in memory.
    print("Building FAISS index (this can take a moment) ...")
    vector_store = FAISS.from_documents(chunks, embeddings)

    # 5. Save the index to disk so app.py can load it later.
    vector_store.save_local(VECTOR_STORE_DIR)
    print(f"Done! Vector store saved to '{VECTOR_STORE_DIR}/'.")
    print("You can now run:  streamlit run app.py")


if __name__ == "__main__":
    build_vector_store()
