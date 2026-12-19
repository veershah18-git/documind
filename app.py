"""
DocuMind - Streamlit UI.
Streamlit re-runs this whole script on every interaction, so anything that must
survive (chat history) lives in st.session_state, and anything expensive
(embedding model, vector DB) is cached with lru_cache inside src/ingestion.py.
"""
import streamlit as st
from src import config

from src.generation import answer_question, format_citations
from src.ingestion import delete_source, ingest_pdf, list_sources

st.set_page_config(page_title="DocuMind", page_icon="📄")
# Demo convenience: a fresh container has an empty index, so load the sample handbook once.
@st.cache_resource
def load_sample_if_empty():
    if not list_sources():
        for pdf in sorted(config.SAMPLE_DIR.glob("*.pdf")):
            ingest_pdf(str(pdf), pdf.name)

load_sample_if_empty()
# ---------- session state: chat history lives here ----------
if "messages" not in st.session_state:
    st.session_state.messages = []


def render_assistant(msg: dict) -> None:
    """Answer text, then the sources, then the raw retrieved passages."""
    st.markdown(msg["content"])
    if msg["sources"]:
        st.caption("Sources: " + "  ·  ".join(
            f"📄 {s['source']}, page {s['page']}" for s in msg["sources"]))
    if msg["chunks"]:
        # Transparency: users (and you, while debugging) can verify the answer.
        with st.expander("View retrieved passages"):
            for c in msg["chunks"]:
                st.markdown(f"**{c['source']} · page {c['page']}** "
                            f"(distance {c['distance']})")
                st.write(c["text"])


# ---------- sidebar: documents ----------
with st.sidebar:
    st.title("📄 DocuMind")
    st.caption("Ask questions about your PDFs and get cited answers.")

    uploaded = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Add to knowledge base", disabled=not uploaded, use_container_width=True):
        for f in uploaded:
            with st.spinner(f"Indexing {f.name}..."):
                stats = ingest_pdf(f, f.name)
            if stats["chunks"] == 0:
                st.warning(f"{f.name}: no readable text (scanned PDF?).")
            else:
                st.success(f"{f.name}: {stats['pages']} pages, {stats['chunks']} chunks")

    st.divider()
    indexed = list_sources()
    st.subheader("Indexed documents")
    if not indexed:
        st.info("No documents yet. Upload a PDF to begin.")
    for name in indexed:
        col1, col2 = st.columns([4, 1])
        col1.write(f"📄 {name}")
        if col2.button("🗑", key=f"del_{name}", help=f"Remove {name}"):
            delete_source(name)
            st.rerun()

    selected = st.multiselect("Limit search to (empty = all)", options=indexed)

    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- main area: chat ----------
st.header("Chat with your documents")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "assistant":
            render_assistant(m)
        else:
            st.markdown(m["content"])

question = st.chat_input("Ask a question about your documents",
                         disabled=not indexed)

if question:
    # History sent to the LLM = everything BEFORE this question.
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents..."):
            result = answer_question(question, history, sources=selected or None)
        msg = {
            "role": "assistant",
            "content": format_citations(result["answer"], result["chunks"]),
            "sources": result["sources"],
            "chunks": result["chunks"],
        }
        render_assistant(msg)
    st.session_state.messages.append(msg)