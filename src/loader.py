"""
Simple PDF Loader for RAG Applications

Loads all PDFs from the data folder using LangChain.
"""

import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader

# ---------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------

# Project Root
BASE_DIR = Path(__file__).resolve().parent.parent

# data folder
DATA_DIR = BASE_DIR / "data"


def load_all_pdfs(data_dir=DATA_DIR):
    """
    Load all PDF documents from the data directory.

    Args:
        data_dir (Path): Path to the data folder.

    Returns:
        list: List of LangChain Document objects.
    """

    # Check if data directory exists
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        return []

    # Get all PDF files
    pdf_files = list(data_dir.glob("*.pdf"))

    if not pdf_files:
        logger.warning(f"No PDF files found in {data_dir}")
        return []

    logger.info(f"Found {len(pdf_files)} PDF file(s)")

    all_documents = []

    for pdf_file in pdf_files:

        try:
            logger.info(f"Loading: {pdf_file.name}")

            loader = PyPDFLoader(str(pdf_file))

            documents = loader.load()

            all_documents.extend(documents)

            logger.info(
                f"✓ Loaded {pdf_file.name} ({len(documents)} pages)"
            )

        except Exception as e:
            logger.error(f"Failed to load {pdf_file.name}: {e}")

    logger.info(
        f"Total documents loaded: {len(all_documents)} pages"
    )

    return all_documents


if __name__ == "__main__":

    documents = load_all_pdfs()

    if documents:

        print(f"\n✓ Loaded {len(documents)} pages")

        print("\nFirst Page Preview:\n")

        print(documents[0].page_content[:500])

    else:

        print("No documents loaded.")