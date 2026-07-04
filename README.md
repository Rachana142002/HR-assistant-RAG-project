# 🤖 HR Assistant using Retrieval-Augmented Generation (RAG)

An end-to-end Retrieval-Augmented Generation (RAG) application that answers employee HR-related questions by retrieving relevant information from an Employee Handbook and generating context-aware responses using Groq's Llama 3.3 Large Language Model.

---

## 📌 Project Overview

Traditional chatbots rely only on the knowledge learned during training, which may result in hallucinations or outdated responses. This project implements a Retrieval-Augmented Generation (RAG) pipeline that retrieves relevant information from an employee handbook before generating answers, ensuring responses are grounded in company-specific documents.

The application enables employees to ask natural language questions about HR policies such as leave, attendance, working hours, employee benefits, and workplace conduct.

---

## 🚀 Features

- 📄 PDF document ingestion using PyPDFLoader
- ✂️ Intelligent document chunking using RecursiveCharacterTextSplitter
- 🧠 Semantic embeddings using HuggingFace MiniLM
- 🔍 Fast similarity search using FAISS Vector Database
- 💬 Prompt Engineering for grounded responses
- 🤖 Answer generation using Groq Llama 3.3 70B
- ⚡ FastAPI backend with REST endpoints
- 🌐 Interactive Streamlit web interface
- 📚 Context-aware HR policy question answering

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|------------|
| Programming Language | Python |
| LLM | Groq Llama 3.3 70B Versatile |
| Framework | LangChain |
| Embeddings | HuggingFace all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| API | FastAPI |
| Frontend | Streamlit |
| PDF Processing | PyPDFLoader |
| Environment | Python 3.12 |

---

## 🏗️ Project Architecture

```
                Employee Handbook (PDF)
                         │
                         ▼
                  PDF Loader
                         │
                         ▼
                  Text Chunking
                         │
                         ▼
            HuggingFace Embeddings
                         │
                         ▼
                FAISS Vector Store
                         │
                         ▼
                  User Question
                         │
                         ▼
               Similarity Search
                         │
                         ▼
             Top-k Relevant Chunks
                         │
                         ▼
               Prompt Engineering
                         │
                         ▼
             Groq Llama 3.3 (LLM)
                         │
                         ▼
                Context-Aware Answer
                         │
                         ▼
         FastAPI Backend / Streamlit UI
```

---

## 📁 Project Structure

```
HR-Assistant-RAG/
│
├── data/
│   └── Sample Employee Handbook.pdf
│
├── src/
│   ├── loader.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── retriever.py
│   ├── prompts.py
│   ├── rag_pipeline.py
│   └── __init__.py
│
├── vectorstore/
│
├── app.py
├── streamlit_app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### Clone the Repository

```bash
git clone https://github.com/yourusername/HR-Assistant-RAG.git

cd HR-Assistant-RAG
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows

```bash
venv\Scripts\activate
```

Linux / Mac

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Configure Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
```

Generate a free API key from:

https://console.groq.com

---

## ▶️ Run the Application

### Step 1 – Generate Embeddings

```bash
python -m src.embeddings
```

---

### Step 2 – Run FastAPI

```bash
uvicorn app:app --reload
```

Open Swagger UI:

```
http://127.0.0.1:8000/docs
```

---

### Step 3 – Run Streamlit

```bash
streamlit run streamlit_app.py
```

---

## 💡 Example Questions

- What is the leave policy?
- How many vacation days do employees receive?
- What are the working hours?
- Explain the attendance policy.
- What benefits are available to employees?
- Summarize the employee leave policy.
- Compare vacation leave and personal leave.

---

## 📸 Sample Output

**Question**

```
What is the leave policy?
```

**Answer**

```
Employees are entitled to annual leave according to the company's leave policy. Leave requests should be submitted in advance and approved by the reporting manager.
```

---

## 🔄 RAG Workflow

1. Load Employee Handbook PDF
2. Split document into chunks
3. Generate embeddings using MiniLM
4. Store embeddings in FAISS
5. Receive user question
6. Retrieve top relevant chunks
7. Construct prompt
8. Generate answer using Groq LLM
9. Display response

---

## 🎯 Future Improvements

- Hybrid Search (Keyword + Semantic Search)
- Source citation with page numbers
- Conversation memory
- Multi-document support
- Metadata filtering
- Role-based access control
- Deployment using Docker
- Cloud deployment on AWS/Azure

---

## 📈 Learning Outcomes

Through this project, I gained practical experience in:

- Retrieval-Augmented Generation (RAG)
- LangChain
- Vector Databases (FAISS)
- Embedding Models
- Prompt Engineering
- FastAPI
- Streamlit
- Large Language Models (LLMs)
- Semantic Search

---

## 👩‍💻 Author

**Rachana Nandipati**

LinkedIn: www.linkedin.com/in/rachana-supriya-n

GitHub: Rachana142002

---

## 📄 License

This project is developed for educational and portfolio purposes.