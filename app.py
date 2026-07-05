import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import chromadb
import uuid
import tempfile

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Enterprise Document Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #0f1117; color: #e2e8f0; }
    [data-testid="stSidebar"] { background-color: #161b27; border-right: 1px solid #2a2f3e; }
    .user-bubble {
        background: #1e2534; border-left: 4px solid #4f8ef7;
        border-radius: 8px; padding: 12px 16px; margin: 8px 0; color: #e2e8f0;
    }
    .ai-bubble {
        background: #161b27; border-left: 4px solid #38bdf8;
        border-radius: 8px; padding: 12px 16px; margin: 8px 0; color: #e2e8f0;
    }
    .source-tag {
        background: #1e2a3a; border: 1px solid #2563eb; border-radius: 4px;
        padding: 2px 8px; font-size: 11px; color: #93c5fd;
        margin: 2px 3px 2px 0; display: inline-block;
    }
    h1, h2, h3 { color: #e2e8f0 !important; }
    p, li { color: #94a3b8 !important; }
    .status-box {
        background: #0d1f0d; border: 1px solid #166534; border-radius: 8px;
        padding: 10px 14px; color: #86efac; font-size: 13px; margin-top: 8px;
    }
    .login-box {
        background: #161b27; border: 1px solid #2a2f3e; border-radius: 12px;
        padding: 40px; max-width: 420px; margin: 80px auto;
    }
    .role-badge-admin   { background:#3b1f6e; border:1px solid #7c3aed; border-radius:6px; padding:3px 10px; color:#c4b5fd; font-size:12px; }
    .role-badge-hr      { background:#1e3a2f; border:1px solid #059669; border-radius:6px; padding:3px 10px; color:#6ee7b7; font-size:12px; }
    .role-badge-finance { background:#1e2a3a; border:1px solid #2563eb; border-radius:6px; padding:3px 10px; color:#93c5fd; font-size:12px; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# USER ROLES — Add/remove users here
# ═══════════════════════════════════════════════════════════════════════════════
USERS = {
    "admin":   {"password": "admin123", "role": "admin",   "name": "Admin"},
    "ravi":    {"password": "hr123",    "role": "hr",      "name": "Ravi (HR)"},
    "priya":   {"password": "fin123",   "role": "finance", "name": "Priya (Finance)"},
}

ROLE_COLORS = {
    "admin":   "role-badge-admin",
    "hr":      "role-badge-hr",
    "finance": "role-badge-finance",
}


# ═══════════════════════════════════════════════════════════════════════════════
# LOGIN PAGE
# ═══════════════════════════════════════════════════════════════════════════════
def login_page():
    st.markdown("""
        <div style='text-align:center; margin-top:60px;'>
            <h1 style='color:#e2e8f0;'>📄 Enterprise Document Assistant</h1>
            <p style='color:#94a3b8;'>Secure role-based document intelligence</p>
        </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        st.markdown("### 🔐 Login")
        username = st.text_input("Username", placeholder="Enter username")
        password = st.text_input("Password", type="password", placeholder="Enter password")

        if st.button("Login", use_container_width=True, type="primary"):
            if username in USERS:
                if USERS[username]["password"] == password:
                    st.session_state.logged_in = True
                    st.session_state.username  = username
                    st.session_state.role      = USERS[username]["role"]
                    st.session_state.name      = USERS[username]["name"]
                    st.rerun()
                else:
                    st.error("❌ Wrong password!")
            else:
                st.error("❌ User not found!")

        st.markdown("---")
        st.markdown("""
        <small style='color:#475569;'>
        Demo credentials:<br>
        admin / admin123 &nbsp;|&nbsp; ravi / hr123 &nbsp;|&nbsp; priya / fin123
        </small>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Classes — exact match to your notebook
# ═══════════════════════════════════════════════════════════════════════════════

class Data_Ingestion:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path

    def load_documents(self):
        loader = PyPDFLoader(self.pdf_path)
        documents = loader.load()
        return documents

    def split_documents(self, documents, chunk_size=500, chunk_overlap=50):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        chunks = splitter.split_documents(documents)
        return chunks


class Embedding_Model:
    def __init__(self, model_name='sentence-transformers/all-MiniLM-L6-v2'):
        self.embedding_model = HuggingFaceEmbeddings(model_name=model_name)

    def create_embedding(self, documents):
        texts = [docs.page_content for docs in documents]
        embedding = self.embedding_model.embed_documents(texts)
        return embedding

    def embed_query(self, query):
        return self.embedding_model.embed_query(query)


class Vectorstore:
    def __init__(self, collection_name="enterprise-documents", persistant_directory="./vector_db"):
        os.makedirs(persistant_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persistant_directory)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_documents(self, documents, embeddings, role="admin"):
        ids       = [str(uuid.uuid4()) for _ in documents]
        texts     = [text.page_content for text in documents]
        # Inject role into every chunk's metadata
        metadatas = []
        for text in documents:
            meta = dict(text.metadata)
            meta["role"] = role
            metadatas.append(meta)

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def similarity_search(self, query_embedding, top_k=5, role=None):
        # Build where filter
        if role and role != "admin":
            where = {"role": {"$eq": role}}
        else:
            where = None  # admin sees everything

        if where:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where
            )
        else:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
        return results


class RAG_Pipeline:
    def __init__(self, vector_store, embedding_model, llm):
        self.vector_store    = vector_store
        self.embedding_model = embedding_model
        self.llm             = llm

        self.prompt = ChatPromptTemplate.from_template("""
You are EnterpriseDoc AI, an intelligent Enterprise Document Assistant designed to answer questions using enterprise documents.

Your responsibilities:
1. Use the retrieved document context as the primary source of truth.
2. Answer the user's question accurately, clearly, and professionally.
3. If the answer exists across multiple retrieved chunks, combine them into one coherent response.
4. Never generate, assume, or hallucinate information that is not present in the retrieved context.
5. If the retrieved context does not contain enough information, respond with:
   "I couldn't find sufficient information in the uploaded documents to answer this question."
6. If the user asks for a summary, provide a concise summary based only on the retrieved context.
7. If the user asks for an explanation, explain the concept in simple and easy-to-understand language while remaining faithful to the retrieved information.
8. Preserve important technical terms and document-specific terminology.
9. Use bullet points or numbered lists whenever they improve readability.
10. Maintain a professional, concise, and helpful tone.

Retrieved Document Context:
{context}

User Question:
{question}

Provide the best possible answer based only on the retrieved context.
""")

    def ask(self, query, role=None):
        query_embedding = self.embedding_model.embed_query(query)
        results = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=5,
            role=role
        )
        context   = "\n\n".join(results["documents"][0])
        metadatas = results["metadatas"][0]
        formatted_prompt = self.prompt.format(context=context, question=query)
        response  = self.llm.invoke(formatted_prompt)
        return response.content, metadatas


# ═══════════════════════════════════════════════════════════════════════════════
# Cached resources
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading embedding model (first time only)…")
def load_embedding_model():
    return Embedding_Model()

@st.cache_resource(show_spinner=False)
def load_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        max_retries=3,
    )

@st.cache_resource(show_spinner=False)
def load_vectorstore():
    return Vectorstore()


# ═══════════════════════════════════════════════════════════════════════════════
# Session state init
# ═══════════════════════════════════════════════════════════════════════════════
for k, v in {
    "logged_in":     False,
    "username":      "",
    "role":          "",
    "name":          "",
    "chat_history":  [],
    "doc_loaded":    False,
    "doc_name":      "",
    "indexed_files": set(),
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ═══════════════════════════════════════════════════════════════════════════════
# GATE: show login if not authenticated
# ═══════════════════════════════════════════════════════════════════════════════
if not st.session_state.logged_in:
    login_page()
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — only shown after login
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    # User info
    role_class = ROLE_COLORS.get(st.session_state.role, "role-badge-admin")
    st.markdown(f"""
        <div style='margin-bottom:16px;'>
            <p style='color:#94a3b8; margin:0; font-size:13px;'>Logged in as</p>
            <p style='color:#e2e8f0; font-weight:600; margin:2px 0;'>{st.session_state.name}</p>
            <span class='{role_class}'>🔑 {st.session_state.role.upper()}</span>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## ⚙️ Settings")

    uploaded_file = st.file_uploader("📂 Upload PDF", type=["pdf"])
    chunk_size    = st.slider("Chunk size",    200, 1000, 500, 50)
    chunk_overlap = st.slider("Chunk overlap",   0,  200,  50, 10)

    # Admin can choose which role to tag the document for
    if st.session_state.role == "admin":
        doc_role = st.selectbox(
            "📌 Tag document for role:",
            ["admin", "hr", "finance"],
            help="Admin can upload documents for any role"
        )
    else:
        doc_role = st.session_state.role
        st.info(f"📌 Document will be tagged for: **{doc_role}**")

    process_btn = st.button("▶ Process Document", use_container_width=True, type="primary")

    if process_btn:
        if not uploaded_file:
            st.warning("Please upload a PDF first.")
        else:
            file_key = f"{uploaded_file.name}|{chunk_size}|{chunk_overlap}|{doc_role}"

            if file_key in st.session_state.indexed_files:
                st.session_state.doc_loaded = True
                st.session_state.doc_name   = uploaded_file.name
                st.info("Already indexed — ready to chat!")
            else:
                progress = st.progress(0, text="Saving file…")

                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                progress.progress(20, text="Loading & splitting PDF…")
                ingestion = Data_Ingestion(pdf_path=tmp_path)
                documents = ingestion.load_documents()
                chunks    = ingestion.split_documents(documents, chunk_size, chunk_overlap)

                progress.progress(50, text="Creating embeddings…")
                emb_model  = load_embedding_model()
                embeddings = emb_model.create_embedding(chunks)

                progress.progress(80, text="Storing in ChromaDB…")
                vs = load_vectorstore()
                vs.add_documents(chunks, embeddings, role=doc_role)  # ← role tagged here

                os.unlink(tmp_path)
                progress.progress(100, text="Done!")

                st.session_state.indexed_files.add(file_key)
                st.session_state.doc_loaded   = True
                st.session_state.doc_name     = uploaded_file.name
                st.session_state.chat_history = []

                st.markdown(
                    f'<div class="status-box">✅ {len(chunks)} chunks indexed from {len(documents)} pages.<br>Tagged as: <b>{doc_role}</b></div>',
                    unsafe_allow_html=True
                )

    if st.session_state.doc_loaded:
        st.markdown(f"**Active:** `{st.session_state.doc_name}`")

    st.markdown("---")

    if st.button("🗑 Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    # Logout button at bottom
    st.markdown("---")
    if st.button("🚪 Logout", use_container_width=True):
        st.session_state.clear()
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN — header
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("# 📄 Enterprise Document Assistant")
st.markdown(f"Upload a PDF in the sidebar, then ask anything about it. &nbsp; 🔑 Role: **{st.session_state.role.upper()}**")
st.markdown("---")

# Chat history display
for turn in st.session_state.chat_history:
    st.markdown(f'<div class="user-bubble">🧑 <b>You:</b> {turn["question"]}</div>', unsafe_allow_html=True)
    sources = "".join(
        f'<span class="source-tag">Page {m.get("page","?")} | {os.path.basename(str(m.get("source","unknown")))} | 🔑 {m.get("role","?")}</span>'
        for m in turn["metadatas"]
    )
    st.markdown(
        f'<div class="ai-bubble">🤖 <b>AI:</b> {turn["answer"]}<br><br><small>Sources: {sources}</small></div>',
        unsafe_allow_html=True,
    )

st.markdown("---")

# Chat input
if not st.session_state.doc_loaded:
    st.info("⬅️ Upload and process a PDF from the sidebar to begin.")
else:
    with st.form("chat_form", clear_on_submit=True):
        cols = st.columns([9, 1])
        with cols[0]:
            user_query = st.text_input(
                "q", placeholder="Ask a question about your document…",
                label_visibility="collapsed"
            )
        with cols[1]:
            send = st.form_submit_button("Send", use_container_width=True, type="primary")

    if send and user_query.strip():
        with st.spinner("Thinking…"):
            rag = RAG_Pipeline(
                vector_store    = load_vectorstore(),
                embedding_model = load_embedding_model(),
                llm             = load_llm(),
            )
            # Pass user's role to filter documents
            answer, metadatas = rag.ask(
                user_query.strip(),
                role=st.session_state.role
            )

        st.session_state.chat_history.append({
            "question":  user_query.strip(),
            "answer":    answer,
            "metadatas": metadatas,
        })
        st.rerun()