"""
Chat with your PDF — Retrieval-Augmented Generation (RAG) with Streamlit + Groq.
Reads an uploaded PDF, retrieves the most relevant chunks using TF-IDF similarity,
and asks a free Groq LLM to answer strictly from those excerpts with page numbers.
"""

import io
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Page setup ---
st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="wide")
st.title("Chat with your PDF")
st.caption("Retrieval-Augmented Generation with Streamlit + Groq")

# --- Load Groq API key safely from Streamlit secrets ---
try:
    API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    API_KEY = None

if not API_KEY:
    st.error(
        'Groq API key not found. Add `GROQ_API_KEY = "gsk_..."` in '
        "Streamlit Cloud (**Settings → Secrets**) or `.streamlit/secrets.toml` locally."
    )
    st.stop()

client = Groq(api_key=API_KEY)


# --- Helper functions ---
@st.cache_data(ttl=3600)
def fetch_groq_chat_models() -> list[str]:
    """Fetch active chat models from Groq and exclude audio/guard models."""
    excluded = ("whisper", "tts", "playai", "guard", "safeguard", "embed", "orpheus")
    try:
        models = client.models.list().data
        chat_models = sorted(
            m.id for m in models if not any(word in m.id.lower() for word in excluded)
        )
        return chat_models or ["llama-3.3-70b-versatile"]
    except Exception:
        return ["llama-3.3-70b-versatile"]


@st.cache_data(show_spinner=False)
def extract_pdf_chunks(pdf_bytes: bytes, chunk_size: int, overlap: int) -> list[dict]:
    """Extract text page by page and split into overlapping character chunks."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    step = max(1, chunk_size - overlap)
    chunks = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        for start in range(0, len(text), step):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append({"page": page_num, "text": piece})
            if start + chunk_size >= len(text):
                break
    return chunks


def retrieve_top_chunks(question: str, chunks: list[dict], top_k: int) -> list[dict]:
    """Rank chunks against the question using TF-IDF cosine similarity."""
    texts = [c["text"] for c in chunks]
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(texts + [question])
    except ValueError:
        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform(texts + [question])

    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranked_idx = scores.argsort()[::-1]

    # Pick top matching chunks; fall back to opening chunks for broad summary queries
    selected = [chunks[i] for i in ranked_idx[:top_k] if scores[i] > 0]
    return selected if selected else chunks[:top_k]


def ask_groq(model: str, temperature: float, question: str, sources: list[dict]) -> str:
    """Send retrieved PDF excerpts and the user question to Groq."""
    context = "\n\n".join(f"[Page {s['page']}]\n{s['text']}" for s in sources)
    system_prompt = (
        "You are a helpful PDF assistant. Answer the user's question using ONLY "
        "the provided PDF excerpts below. Always cite the page number(s) you used "
        "(for example: Page 2 or Pages 2, 4). If the answer is not in the excerpts, "
        "clearly say that the uploaded PDF does not contain that information—do not guess."
    )
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"PDF Excerpts:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return response.choices[0].message.content


# --- Sidebar controls ---
with st.sidebar:
    st.subheader("📄 Documents")
    uploaded_pdf = st.file_uploader("Upload a PDF file", type=["pdf"])

    st.subheader("⚙️ Settings")
    models = fetch_groq_chat_models()
    default_idx = models.index("llama-3.3-70b-versatile") if "llama-3.3-70b-versatile" in models else 0
    selected_model = st.selectbox("Groq model", models, index=default_idx)

    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    top_k = st.slider("Chunks retrieved per question", 1, 10, 5)
    chunk_size = st.slider("Chunk size (characters)", 500, 2000, 1000, 100)
    chunk_overlap = st.slider("Chunk overlap (characters)", 0, 400, 200, 50)

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Manage chat state & reset when a new PDF is uploaded ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_key" not in st.session_state:
    st.session_state.pdf_key = None

if not uploaded_pdf:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

current_pdf_key = (uploaded_pdf.name, uploaded_pdf.size)
if st.session_state.pdf_key != current_pdf_key:
    st.session_state.pdf_key = current_pdf_key
    st.session_state.messages = []

# --- Process uploaded PDF ---
try:
    chunks = extract_pdf_chunks(uploaded_pdf.getvalue(), chunk_size, chunk_overlap)
except Exception as exc:
    st.error(f"Could not read this PDF file: {exc}")
    st.stop()

if not chunks:
    st.warning(
        "No readable text was found in this PDF. It may be a scanned image or "
        "protected file. Please upload a text-based PDF."
    )
    st.stop()

pages_found = len({c["page"] for c in chunks})
st.success(f"Loaded **{uploaded_pdf.name}** ({pages_found} readable page(s), {len(chunks)} chunks).")

# --- Display chat history ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Pages used"):
                for src in msg["sources"]:
                    st.markdown(f"**Page {src['page']}:** {src['text']}")

# --- Handle new user question ---
if prompt := st.chat_input("Ask a question about your PDF..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching PDF and generating answer..."):
            sources = retrieve_top_chunks(prompt, chunks, top_k)
            try:
                answer = ask_groq(selected_model, temperature, prompt, sources)
            except Exception as exc:
                answer = f"Error contacting Groq API: {exc}"
        st.markdown(answer)
        with st.expander("Pages used"):
            for src in sources:
                st.markdown(f"**Page {src['page']}:** {src['text']}")

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
