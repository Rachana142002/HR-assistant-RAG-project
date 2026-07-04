"""
Simple Text Chunker for RAG Applications

Splits loaded documents into smaller chunks for embedding.
"""

import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import loader
from src.loader import load_all_pdfs

# ---------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def chunk_documents(documents, chunk_size=500, chunk_overlap=100):
    """
    Split documents into smaller chunks.

    Args:
        documents: List of LangChain Document objects
        chunk_size: Maximum characters per chunk
        chunk_overlap: Overlap between chunks

    Returns:
        List of chunked Document objects
    """

    logger.info(f"Starting chunking of {len(documents)} documents")
    logger.info(f"Chunk Size = {chunk_size}")
    logger.info(f"Chunk Overlap = {chunk_overlap}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            " ",
            ""
        ]
    )

    chunks = splitter.split_documents(documents)

    logger.info(f"✓ Created {len(chunks)} chunks")

    if chunks:

        avg_size = sum(
            len(chunk.page_content)
            for chunk in chunks
        ) / len(chunks)

        logger.info(f"Average Chunk Size: {avg_size:.0f} characters")

    return chunks


if __name__ == "__main__":

    logger.info("Loading PDF documents...")

    documents = load_all_pdfs()

    if not documents:

        print("No documents found.")

    else:

        logger.info("Chunking documents...")

        chunks = chunk_documents(documents)

        print(f"\n✓ Loaded {len(documents)} pages")

        print(f"✓ Created {len(chunks)} chunks")

        print("\nFirst Chunk Preview:\n")

        print(chunks[0].page_content[:500])

        print("\nMetadata:")

        print(chunks[0].metadata)