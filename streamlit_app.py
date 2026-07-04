"""
Streamlit Frontend for HR Assistant RAG
"""

import streamlit as st

from src.retriever import load_embeddings, load_vectorstore
from src.rag_pipeline import initialize_llm, rag_pipeline

# ---------------------------------------------------
# Page Configuration
# ---------------------------------------------------

st.set_page_config(
    page_title="HR Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 HR Assistant")
st.write("Ask me anything about the Employee Handbook!")

# ---------------------------------------------------
# Load Models (only once)
# ---------------------------------------------------

@st.cache_resource
def load_resources():

    embeddings = load_embeddings()

    vectorstore = load_vectorstore(embeddings)

    llm = initialize_llm()

    return vectorstore, llm


vectorstore, llm = load_resources()

# ---------------------------------------------------
# User Input
# ---------------------------------------------------

question = st.text_input("Enter your question:")

if st.button("Ask"):

    if question.strip() == "":
        st.warning("Please enter a question.")
    else:

        with st.spinner("Searching Employee Handbook..."):

            answer = rag_pipeline(
                question,
                vectorstore,
                llm
            )

        st.success("Answer")

        st.write(answer)