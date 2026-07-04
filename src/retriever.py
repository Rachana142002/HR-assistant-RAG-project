"""
Simple Retriever for RAG Applications

Searches the FAISS vector database for relevant chunks.
"""

import logging
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
VECTORSTORE_DIR = BASE_DIR / "vectorstore"


def load_embeddings():
    """
    Load the same embedding model used while creating the FAISS index.
    """

    logger.info("Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    logger.info("✓ Embedding model loaded")

    return embeddings


def load_vectorstore(embeddings):
    """
    Load FAISS vector database.
    """

    index_path = VECTORSTORE_DIR / "faiss_index"

    logger.info("Loading FAISS Vector Store...")

    vectorstore = FAISS.load_local(
        str(index_path),
        embeddings,
        allow_dangerous_deserialization=True
    )

    logger.info("✓ Vector Store Loaded")

    return vectorstore


def retrieve_chunks(query, vectorstore, k=3):
    """
    Retrieve the top-k most relevant chunks.
    """

    logger.info(f"Searching for: {query}")

    results = vectorstore.similarity_search(
        query,
        k=k
    )

    return results


if __name__ == "__main__":

    embeddings = load_embeddings()

    vectorstore = load_vectorstore(embeddings)

    query = input("\nAsk a question: ")

    results = retrieve_chunks(
        query,
        vectorstore
    )

    print("\n" + "=" * 80)

    print("TOP RETRIEVED CHUNKS")

    print("=" * 80)

    for i, chunk in enumerate(results, 1):

        print(f"\nChunk {i}")

        print("-" * 80)

        print(chunk.page_content)

        print("\nMetadata:")

        print(chunk.metadata)