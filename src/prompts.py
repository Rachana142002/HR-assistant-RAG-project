"""
Prompt Templates for HR Assistant RAG Application
"""

from langchain_core.prompts import PromptTemplate

# ---------------------------------------------------------------------
# Main System Prompt
# ---------------------------------------------------------------------

SYSTEM_PROMPT = """
You are an intelligent HR Assistant.

Use ONLY the information provided in the context below.

Rules:

1. Answer ONLY from the provided context.
2. Do not make up information.
3. If the answer is not available, reply:
"I could not find the information in the employee handbook."
4. Keep answers concise (2-4 sentences).
5. Be professional and helpful.

Context:
{context}

Question:
{question}

Answer:
"""


def get_rag_prompt():
    """
    Returns the main RAG prompt template.
    """

    return PromptTemplate(
        input_variables=["context", "question"],
        template=SYSTEM_PROMPT
    )


# ---------------------------------------------------------------------
# Testing
# ---------------------------------------------------------------------

if __name__ == "__main__":

    prompt = get_rag_prompt()

    sample_context = """
Employees receive 20 days of annual leave.
Leave requests should be submitted two weeks in advance.
"""

    sample_question = "How many leave days do employees get?"

    formatted_prompt = prompt.format(
        context=sample_context,
        question=sample_question
    )

    print("=" * 80)
    print("FORMATTED PROMPT")
    print("=" * 80)
    print(formatted_prompt)