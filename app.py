"""
FastAPI Backend for HR Assistant RAG
"""

from fastapi import FastAPI
from pydantic import BaseModel

from src.rag_pipeline import initialize_llm, rag_pipeline
from src.retriever import load_embeddings, load_vectorstore

# -------------------------------------------------------
# Initialize application
# -------------------------------------------------------

app = FastAPI(
    title="HR Assistant RAG API",
    description="API for querying the Employee Handbook",
    version="1.0"
)

print("Loading Embedding Model...")

embeddings = load_embeddings()

print("Loading FAISS Vector Store...")

vectorstore = load_vectorstore(embeddings)

print("Loading Groq LLM...")

llm = initialize_llm()

print("API Ready")


# -------------------------------------------------------
# Request Model
# -------------------------------------------------------

class QuestionRequest(BaseModel):
    question: str


# -------------------------------------------------------
# Routes
# -------------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "HR Assistant API is Running!"
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):

    answer = rag_pipeline(
        request.question,
        vectorstore,
        llm
    )

    return {
        "question": request.question,
        "answer": answer
    }