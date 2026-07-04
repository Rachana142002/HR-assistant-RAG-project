"""
RAG Pipeline for HR Assistant

Combines Retrieval + Prompt Engineering + Groq LLM.
"""

import logging
import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq

from src.prompts import get_rag_prompt
from src.retriever import load_embeddings, load_vectorstore, retrieve_chunks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

load_dotenv()


def initialize_llm():
    """
    Initialize Groq LLM.
    """

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env")

    llm = ChatGroq(
        model_name="llama-3.3-70b-versatile",
        temperature=0.2,
        api_key=api_key
    )

    logger.info("✓ Groq LLM Initialized")

    return llm


def rag_pipeline(question, vectorstore, llm):
    """
    Complete RAG Pipeline.
    """

    logger.info("Retrieving relevant chunks...")

    chunks = retrieve_chunks(
        question,
        vectorstore,
        k=3
    )

    context = "\n\n".join(
        chunk.page_content
        for chunk in chunks
    )

    prompt = get_rag_prompt()

    final_prompt = prompt.format(
        context=context,
        question=question
    )

    logger.info("Generating answer...")

    response = llm.invoke(final_prompt)

    return response.content

if __name__ == "__main__":


    embeddings = load_embeddings()

    vectorstore = load_vectorstore(embeddings)

    llm = initialize_llm()

    print("=" * 80)
    print("HR Assistant")
    print("=" * 80)

    while True:

        question = input("\nAsk a question (type 'quit' to exit): ")

        if question.lower() == "quit":
            break

        answer = rag_pipeline(
            question,
            vectorstore,
            llm
        )

        print("\nAnswer\n")

        print(answer)

        print("\n" + "=" * 80)