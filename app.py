"""
The Reading Room — a chat-with-your-PDF RAG app.

Pipeline: PDF upload -> chunk -> embed (HuggingFace) -> store (Chroma, in-memory
per session) -> retrieve (MMR) -> answer (Mistral).

Run with:  streamlit run app.py
"""

import os
import tempfile
import time
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="The Reading Room",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Design tokens & CSS
#   Palette:  ink navy #12151C, panel #1B2029, card #232A36,
#             brass accent #C9A667, parchment text #EDE7D8, muted #8B93A1
#   Type:     display -> Fraunces (serif, characterful)
#             body    -> Inter
#             utility -> JetBrains Mono (catalog numbers, status)
#   Signature: library "accession card" — every processed document gets a
#              stamped catalog number and a hand-set index card in the sidebar.
# --------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --ink:        #12151C;
    --panel:      #1B2029;
    --card:       #232A36;
    --card-hi:    #2B3341;
    --brass:      #C9A667;
    --brass-dim:  #8D7647;
    --parchment:  #EDE7D8;
    --muted:      #8B93A1;
    --rule:       #333B49;
    --good:       #7FA98E;
}

html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }

.stApp {
    background:
        radial-gradient(1200px 500px at 15% -10%, rgba(201,166,103,0.07), transparent 60%),
        var(--ink);
    color: var(--parchment);
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: var(--panel);
    border-right: 1px solid var(--rule);
}
[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }

.sb-title {
    font-family: 'Fraunces', serif;
    font-size: 1.5rem;
    font-weight: 600;
    color: var(--parchment);
    letter-spacing: 0.01em;
    margin-bottom: 0.1rem;
}
.sb-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--brass);
    text-transform: uppercase;
    letter-spacing: 0.14em;
    margin-bottom: 1.1rem;
}
.sb-divider {
    border: none;
    border-top: 1px dashed var(--rule);
    margin: 1.1rem 0;
}
.sb-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 0.4rem;
}

/* catalog / accession card */
.catalog-card {
    background: var(--card);
    border: 1px solid var(--rule);
    border-left: 3px solid var(--brass);
    border-radius: 3px;
    padding: 0.55rem 0.7rem;
    margin-bottom: 0.55rem;
    font-family: 'JetBrains Mono', monospace;
}
.catalog-num {
    color: var(--brass);
    font-size: 0.68rem;
    letter-spacing: 0.08em;
}
.catalog-name {
    color: var(--parchment);
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
    font-weight: 500;
    margin-top: 0.1rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.catalog-meta {
    color: var(--muted);
    font-size: 0.68rem;
    margin-top: 0.15rem;
}

/* ---------- Hero ---------- */
.hero {
    padding: 1.4rem 0 1.1rem 0;
    border-bottom: 1px solid var(--rule);
    margin-bottom: 1.3rem;
}
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--brass);
    text-transform: uppercase;
    letter-spacing: 0.18em;
    margin-bottom: 0.5rem;
}
.hero-title {
    font-family: 'Fraunces', serif;
    font-size: 2.6rem;
    font-weight: 600;
    line-height: 1.08;
    color: var(--parchment);
    margin: 0;
}
.hero-title em {
    color: var(--brass);
    font-style: italic;
}
.hero-desc {
    color: var(--muted);
    font-size: 0.95rem;
    margin-top: 0.6rem;
    max-width: 640px;
}

/* ---------- Stat strip ---------- */
.stat-row { display: flex; gap: 0.8rem; margin: 1rem 0 1.6rem 0; flex-wrap: wrap; }
.stat-card {
    background: var(--card);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 0.7rem 1rem;
    min-width: 140px;
}
.stat-num {
    font-family: 'Fraunces', serif;
    font-size: 1.5rem;
    color: var(--brass);
    font-weight: 600;
}
.stat-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
}

/* ---------- Empty state ---------- */
.empty-shelf {
    border: 1px dashed var(--rule);
    border-radius: 8px;
    padding: 2.4rem 1.5rem;
    text-align: center;
    color: var(--muted);
    background: rgba(255,255,255,0.015);
}
.empty-shelf .glyph { font-size: 1.8rem; margin-bottom: 0.6rem; }
.empty-shelf .title {
    font-family: 'Fraunces', serif;
    color: var(--parchment);
    font-size: 1.15rem;
    margin-bottom: 0.3rem;
}

/* ---------- Chat ---------- */
[data-testid="stChatMessage"] {
    background: var(--card);
    border: 1px solid var(--rule);
    border-radius: 10px;
    padding: 0.2rem 0.4rem;
    margin-bottom: 0.6rem;
}
.src-tag {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    color: var(--brass);
    background: rgba(201,166,103,0.10);
    border: 1px solid rgba(201,166,103,0.35);
    border-radius: 3px;
    padding: 0.1rem 0.4rem;
    margin: 0.15rem 0.25rem 0 0;
}

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
    background: var(--brass);
    color: #191410;
    border: none;
    font-weight: 600;
    border-radius: 6px;
    font-family: 'Inter', sans-serif;
    transition: transform 0.08s ease, background 0.15s ease;
}
.stButton > button:hover { background: #DAB878; transform: translateY(-1px); }
.stButton > button:active { transform: translateY(0px); }

/* secondary/ghost button variant */
button[kind="secondary"] {
    background: transparent !important;
    color: var(--muted) !important;
    border: 1px solid var(--rule) !important;
}

/* file uploader */
[data-testid="stFileUploaderDropzone"] {
    background: var(--card);
    border: 1px dashed var(--rule);
}

/* progress bar accent */
.stProgress > div > div > div > div { background-color: var(--brass); }

/* misc text */
.stMarkdown, .stCaption, p, span, label { color: var(--parchment); }
::placeholder { color: var(--muted) !important; }

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
defaults = {
    "vectorstore": None,
    "documents": [],       # list of {"name", "pages", "chunks", "time"}
    "messages": [],         # chat history: {"role", "content", "sources"}
    "mistral_key_set": bool(os.getenv("MISTRAL_API_KEY")),
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

EMBED_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)


def get_llm():
    return ChatMistralAI(model="mistral-small-2506")


PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a careful research assistant working only from the
provided excerpts.

Use ONLY the provided context to answer the question.
If the answer is not present in the context, say exactly:
"I could not find the answer in the document."
Keep answers concise and cite which part of the context you relied on
when helpful.""",
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
""",
        ),
    ]
)


def process_pdf(uploaded_file, chunk_size, chunk_overlap):
    """Load, split, embed and add a single uploaded PDF to the vectorstore."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        chunks = splitter.split_documents(pages)
        for c in chunks:
            c.metadata["source_name"] = uploaded_file.name

        embeddings = get_embeddings()

        if st.session_state.vectorstore is None:
            st.session_state.vectorstore = Chroma.from_documents(
                documents=chunks, embedding=embeddings
            )
        else:
            st.session_state.vectorstore.add_documents(chunks)

        st.session_state.documents.append(
            {
                "name": uploaded_file.name,
                "pages": len(pages),
                "chunks": len(chunks),
                "time": datetime.now().strftime("%H:%M"),
            }
        )
        return len(pages), len(chunks)
    finally:
        os.unlink(tmp_path)


def answer_question(query, k=4, fetch_k=10, lambda_mult=0.5):
    retriever = st.session_state.vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": fetch_k, "lambda_mult": lambda_mult},
    )
    docs = retriever.invoke(query)
    context = "\n\n".join(d.page_content for d in docs)
    final_prompt = PROMPT.invoke({"context": context, "question": query})
    llm = get_llm()
    response = llm.invoke(final_prompt)

    sources = sorted({d.metadata.get("source_name", "document") for d in docs})
    return response.content, sources


# --------------------------------------------------------------------------
# Sidebar — the catalog desk
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sb-title">The Reading Room</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-sub">Archive &amp; Reference Desk</div>', unsafe_allow_html=True)

    if not st.session_state.mistral_key_set:
        st.markdown('<div class="sb-label">Mistral API Key</div>', unsafe_allow_html=True)
        key_input = st.text_input(
            "Mistral API Key", type="password", label_visibility="collapsed",
            placeholder="Paste your key to open the desk",
        )
        if key_input:
            os.environ["MISTRAL_API_KEY"] = key_input
            st.session_state.mistral_key_set = True
            st.rerun()
        st.caption("Stored only for this session.")
        st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)

    st.markdown('<div class="sb-label">Accession — Add Documents</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload PDFs", type=["pdf"], accept_multiple_files=True,
        label_visibility="collapsed",
    )

    with st.expander("Chunking settings"):
        chunk_size = st.slider("Chunk size", 300, 2000, 1000, step=100)
        chunk_overlap = st.slider("Chunk overlap", 0, 500, 200, step=50)

    process_clicked = st.button("📥  Accession into archive", use_container_width=True,
                                 disabled=not uploaded_files or not st.session_state.mistral_key_set)

    if process_clicked and uploaded_files:
        already = {d["name"] for d in st.session_state.documents}
        new_files = [f for f in uploaded_files if f.name not in already]
        if not new_files:
            st.info("These documents are already in the archive.")
        else:
            progress = st.progress(0.0, text="Preparing…")
            for i, f in enumerate(new_files):
                progress.progress(
                    (i) / len(new_files), text=f"Reading {f.name}…"
                )
                pages, chunks = process_pdf(f, chunk_size, chunk_overlap)
                progress.progress(
                    (i + 1) / len(new_files), text=f"Filed {f.name} ({chunks} slips)"
                )
            time.sleep(0.3)
            progress.empty()
            st.success(f"Accessioned {len(new_files)} document(s).")
            st.rerun()

    st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)
    st.markdown('<div class="sb-label">Card Catalog</div>', unsafe_allow_html=True)

    if not st.session_state.documents:
        st.caption("No documents filed yet.")
    else:
        for idx, doc in enumerate(st.session_state.documents, start=1):
            st.markdown(
                f"""<div class="catalog-card">
                        <div class="catalog-num">DOC. {idx:03d} · {doc['time']}</div>
                        <div class="catalog-name">{doc['name']}</div>
                        <div class="catalog-meta">{doc['pages']} pages · {doc['chunks']} slips</div>
                    </div>""",
                unsafe_allow_html=True,
            )

        st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)
        if st.button("🗑  Clear archive", use_container_width=True, type="secondary"):
            st.session_state.vectorstore = None
            st.session_state.documents = []
            st.session_state.messages = []
            st.rerun()

# --------------------------------------------------------------------------
# Main — hero + chat
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-eyebrow">Retrieval-Augmented Reference</div>
        <h1 class="hero-title">Ask the <em>archive</em>,<br>not the internet.</h1>
        <div class="hero-desc">
            File a PDF at the reference desk on the left, and it's split into
            slips, indexed, and made searchable. Every answer below is drawn
            only from what you've filed here.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

doc_count = len(st.session_state.documents)
chunk_count = sum(d["chunks"] for d in st.session_state.documents)
page_count = sum(d["pages"] for d in st.session_state.documents)

st.markdown(
    f"""
    <div class="stat-row">
        <div class="stat-card"><div class="stat-num">{doc_count}</div><div class="stat-label">Documents filed</div></div>
        <div class="stat-card"><div class="stat-num">{page_count}</div><div class="stat-label">Pages read</div></div>
        <div class="stat-card"><div class="stat-num">{chunk_count}</div><div class="stat-label">Indexed slips</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.mistral_key_set:
    st.markdown(
        """<div class="empty-shelf">
              <div class="glyph">🗝️</div>
              <div class="title">The desk is locked</div>
              Add your Mistral API key in the sidebar to open the reading room.
           </div>""",
        unsafe_allow_html=True,
    )
elif st.session_state.vectorstore is None:
    st.markdown(
        """<div class="empty-shelf">
              <div class="glyph">📚</div>
              <div class="title">The shelves are empty</div>
              Upload a PDF in the sidebar and accession it to begin asking questions.
           </div>""",
        unsafe_allow_html=True,
    )
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🖋️" if msg["role"] == "assistant" else "🙋"):
            st.markdown(msg["content"])
            if msg.get("sources"):
                tags = "".join(f'<span class="src-tag">{s}</span>' for s in msg["sources"])
                st.markdown(tags, unsafe_allow_html=True)

    query = st.chat_input("Ask a question about your filed documents…")
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user", avatar="🙋"):
            st.markdown(query)

        with st.chat_message("assistant", avatar="🖋️"):
            with st.spinner("Consulting the slips…"):
                try:
                    answer, sources = answer_question(query)
                except Exception as e:
                    answer, sources = f"The desk hit a snag: {e}", []
            st.markdown(answer)
            if sources:
                tags = "".join(f'<span class="src-tag">{s}</span>' for s in sources)
                st.markdown(tags, unsafe_allow_html=True)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
