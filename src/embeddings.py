"""
Simple Embeddings Generator for RAG Applications

Converts document chunks into embeddings and stores them in FAISS.
"""

import logging
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from src.loader import load_all_pdfs
from src.chunker import chunk_documents

# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
VECTORSTORE_DIR = BASE_DIR / "vectorstore"


def create_embeddings():
    """
    Load HuggingFace embedding model.
    """

    logger.info("Loading HuggingFace Embedding Model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    logger.info("✓ Embedding model loaded")

    return embeddings


def store_embeddings(chunks, embeddings):
    """
    Create FAISS Vector Store.
    """

    logger.info("Creating FAISS Vector Store...")

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    VECTORSTORE_DIR.mkdir(exist_ok=True)

    vectorstore.save_local(str(VECTORSTORE_DIR / "faiss_index"))

    logger.info("✓ Vector Store Saved")

    return vectorstore


if __name__ == "__main__":

    documents = load_all_pdfs()

    chunks = chunk_documents(documents)

    embeddings = create_embeddings()

    vectorstore = store_embeddings(
        chunks,
        embeddings
    )

    print("\n✓ Embeddings Created Successfully")
    print("✓ FAISS Index Saved")