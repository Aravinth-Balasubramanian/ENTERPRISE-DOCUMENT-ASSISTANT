# 📄 Enterprise Document Assistant

> An intelligent, secure, and role-based document Q&A system powered by RAG (Retrieval-Augmented Generation) and LangChain.

---

## 🌐 Live Demo

🔗 **[Click here to try the app](your_streamlit_url_here)**

| Username | Password | Role |
|----------|----------|------|
| admin | admin123 | Admin (sees all docs) |
| ravi | hr123 | HR (sees HR docs only) |
| priya | fin123 | Finance (sees Finance docs only) |

---

## 📌 About The Project

Most RAG chatbots let everyone see everything — that's not how real companies work.

**Enterprise Document Assistant** solves this by adding **role-based access control** to a RAG pipeline. Different users see only their department's documents, making it truly enterprise-ready.

### Real World Use Case:
- HR uploads employee policies → only HR can query them
- Finance uploads budget reports → only Finance can query them
- Admin uploads company-wide docs → everyone can query them

---

## ✨ Features

- 🔐 **Secure Login System** — username & password authentication
- 👥 **Role-Based Access Control** — HR, Finance, Admin roles
- 📄 **PDF Upload & Processing** — upload any PDF document
- 🤖 **AI-Powered Q&A** — ask anything about your documents
- 🗄️ **Vector Storage** — ChromaDB for fast similarity search
- 💬 **Chat History** — full conversation memory per session
- 📌 **Source Display** — shows which page/document answered
- 🎨 **Dark UI** — professional enterprise-grade interface
- ⚡ **Fast Inference** — powered by Groq's LLaMA 3.3 70B

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| LLM | Groq — LLaMA 3.3 70B Versatile |
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| Embeddings | HuggingFace — all-MiniLM-L6-v2 |
| PDF Processing | PyPDFLoader |
| Language | Python 3.10+ |

---

## 🏗️ Architecture

```
User Login
    ↓
Role Verified (HR / Finance / Admin)
    ↓
Upload PDF → Tag with Role → Store in ChromaDB
    ↓
User Asks Question
    ↓
Query → Embedding → ChromaDB Search (filtered by role)
    ↓
Retrieved Chunks → LLaMA 3.3 (via Groq)
    ↓
Answer + Source displayed in Chat UI
```

---

## 🔐 Role-Based Access Control

```
Admin   → Can upload docs for ANY role
          Can query ALL documents

HR      → Can upload HR documents only
          Can query HR documents only

Finance → Can upload Finance documents only
          Can query Finance documents only
```

---

## 📁 Project Structure

```
enterprise-document-assistant/
│
├── app.py                  # Main Streamlit application
├── .env                    # API keys (not pushed to GitHub)
├── requirements.txt        # Python dependencies
├── vector_db/              # ChromaDB persistent storage
└── README.md               # Project documentation
```

---

## ⚙️ How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/enterprise-document-assistant.git
cd enterprise-document-assistant
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up API keys
Create a `.env` file:
```
GROQ_API_KEY=your_groq_api_key_here
```
Get your free Groq API key at: https://console.groq.com

### 5. Run the app
```bash
streamlit run app.py
```

### 6. Open in browser
```
http://localhost:8501
```

---

## 📦 Requirements

```
streamlit
langchain
langchain-community
langchain-huggingface
langchain-groq
langchain-core
langchain-text-splitters
chromadb
pypdf
sentence-transformers
python-dotenv
```

---

## 🧠 How RAG Works in This Project

1. **PDF Uploaded** → Split into 500-word chunks
2. **Chunks Embedded** → Converted to vectors using HuggingFace
3. **Stored in ChromaDB** → With role metadata tag
4. **User Asks Question** → Query converted to vector
5. **Similarity Search** → Top 5 matching chunks retrieved (filtered by role)
6. **LLM Generates Answer** → Using retrieved chunks as context
7. **Answer Displayed** → With source page references

---

## 🎯 Key Learnings

- Built RAG pipeline from scratch without high-level abstractions
- Implemented metadata filtering in ChromaDB for access control
- Managed Streamlit session state for authentication
- Integrated HuggingFace embeddings with ChromaDB
- Used Groq API for fast LLM inference

---

## 🙋 About Me

**Aravinth** — 4th Year ECE Student  
Passionate about AI, ML, DL, and building real-world applications.

live demo:https://enterprise-document-assistant.streamlit.app


