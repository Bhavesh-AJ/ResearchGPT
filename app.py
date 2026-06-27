"""ResearchGPT — redesigned Streamlit application."""
from __future__ import annotations

import csv
import io
import logging
from typing import Iterable

import streamlit as st

from config import CONFIG, ensure_directories
from modules.chunking import DocumentChunk, split_pages_into_chunks
from modules.embeddings import embed_chunks
from modules.flashcards import generate_flashcards, normalize_flashcard_csv, parse_flashcards
from modules.gap_detector import detect_research_gaps
from modules.literature_review import generate_literature_review
from modules.ollama_client import generate_with_ollama, list_local_models
from modules.pdf_processor import PageText, extract_text_from_pdf
from modules.rag_engine import RagEngine
from modules.summarizer import summarize_paper
from modules.tutor_agent import explain_concept
from modules.vector_store import FaissVectorStore
from modules.viva_agent import generate_viva_questions

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="ResearchGPT",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

[data-testid="stSidebar"] { background: #0f172a; }
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stButton > button {
    background: #3b82f6; color: #fff !important; border: none;
    border-radius: 8px; font-weight: 600;
}
[data-testid="stSidebar"] .stButton > button:hover { background: #2563eb; }

.step-badge {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-radius: 20px;
    font-size: 13px; font-weight: 600; margin-bottom: 6px;
}
.step-done   { background: rgba(16,185,129,0.2);  color: #6ee7b7; }
.step-active { background: rgba(59,130,246,0.2);  color: #93c5fd; }
.step-todo   { background: rgba(255,255,255,0.08); color: rgba(255,255,255,0.45); }

.pill { display: inline-block; padding: 2px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; }
.pill-green  { background: rgba(16,185,129,0.2);  color: #6ee7b7; }
.pill-blue   { background: rgba(59,130,246,0.2);  color: #93c5fd; }
.pill-gray   { background: rgba(255,255,255,0.08); color: rgba(255,255,255,0.5); }
.pill-yellow { background: rgba(251,191,36,0.2);  color: #fcd34d; }

.metric-row { display: flex; gap: 16px; margin-bottom: 20px; flex-wrap: wrap; }
.metric-card {
    background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.15);
    border-radius: 10px; padding: 14px 20px; flex: 1; min-width: 130px;
}
.metric-card .val { font-size: 26px; font-weight: 700; color: inherit; }
.metric-card .lbl { font-size: 12px; opacity: 0.65; margin-top: 2px; }

.fc-grid { display: flex; flex-wrap: wrap; gap: 16px; margin-top: 12px; }
.fc-card {
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 12px; padding: 16px; width: 280px;
}
.fc-card .fc-q { font-weight: 600; color: inherit; font-size: 14px; margin-bottom: 8px; }
.fc-card .fc-a { font-size: 13px; opacity: 0.8; }
.fc-card .fc-p { font-size: 11px; opacity: 0.45; margin-top: 8px; }

.section-divider { border: none; border-top: 1px solid rgba(255,255,255,0.1); margin: 20px 0; }
.tab-header { font-size: 22px; font-weight: 700; color: inherit; margin-bottom: 4px; }
.tab-sub    { font-size: 14px; opacity: 0.65; margin-bottom: 20px; }
</style>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────────
def _init_state() -> None:
    defaults: dict = {
        "pages":          [],
        "chunks":         [],
        "vector_store":   None,
        "processed_files":[],
        "chat_history":   [],
        "cached_summary": {},
        "cached_viva":    {},
        "cached_gaps":    {},
        "cached_litrev":  {},
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)

def _file_set_key() -> str:
    return "_".join(sorted(st.session_state.processed_files))


# ── Processing helpers ─────────────────────────────────────────────────────────
def _process_uploads(uploaded_files, chunk_size, chunk_overlap):
    all_pages = []
    for f in uploaded_files:
        all_pages.extend(extract_text_from_pdf(f, source_id=f.name))
    chunks = split_pages_into_chunks(all_pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return all_pages, chunks

def _build_vector_store(chunks):
    embeddings   = embed_chunks(chunks)
    vector_store = FaissVectorStore.from_embeddings(chunks, embeddings)
    vector_store.save()
    return vector_store


# ── Guards ─────────────────────────────────────────────────────────────────────
def _require_papers(label="Upload and process at least one PDF first.") -> bool:
    if not st.session_state.pages:
        st.info(f"ℹ️ {label}")
        return False
    return True

def _require_index():
    vs = st.session_state.vector_store
    if vs is None or not vs.is_ready:
        st.info("ℹ️ Please process PDFs first — the vector index will be built automatically.")
        return None
    return vs


# ── Sidebar ────────────────────────────────────────────────────────────────────
def _render_sidebar():
    with st.sidebar:
        st.markdown("## 🔬 ResearchGPT")
        st.markdown("Local AI for research paper analysis")
        st.divider()

        files_done = bool(st.session_state.processed_files)
        index_done = bool(st.session_state.vector_store and st.session_state.vector_store.is_ready)

        step1_cls = "step-done"   if files_done else "step-active"
        step2_cls = "step-done"   if index_done else ("step-active" if files_done else "step-todo")
        step3_cls = "step-active" if index_done else "step-todo"

        st.markdown(f"""
        <div class="{step1_cls} step-badge">{'✅' if files_done else '1️⃣'} Upload & Process PDFs</div><br>
        <div class="{step2_cls} step-badge">{'✅' if index_done else '2️⃣'} Build Vector Index</div><br>
        <div class="{step3_cls} step-badge">🧠 Use Features</div>
        """, unsafe_allow_html=True)
        st.divider()

        st.markdown("### 📄 PDF Papers")
        uploaded_files = st.file_uploader(
            "Upload PDFs", type=["pdf"], accept_multiple_files=True,
            label_visibility="collapsed",
        )

        st.markdown("### 🤖 Ollama Model")
        available_models = list_local_models()
        default_idx = (
            available_models.index(CONFIG.default_model)
            if CONFIG.default_model in available_models else 0
        )
        model = st.selectbox(
            "Model", available_models, index=default_idx,
            label_visibility="collapsed",
            help="Only models pulled via `ollama pull <name>` appear here.",
        )

        with st.expander("⚙️ Advanced settings", expanded=False):
            chunk_size = st.slider("Chunk size (characters)",
                min_value=500, max_value=3000, value=CONFIG.chunk_size, step=100,
                help="Smaller = more precise. Larger = more context per chunk.")
            chunk_overlap = st.slider("Chunk overlap (characters)",
                min_value=0, max_value=800, value=CONFIG.chunk_overlap, step=50,
                help="Overlap between chunks to preserve context at boundaries.")
            top_k = st.slider("Retrieval count",
                min_value=1, max_value=10, value=CONFIG.retrieval_top_k,
                help="Number of chunks fetched per question.")

        st.markdown("---")
        if st.button("🚀 Process & Index PDFs", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("⚠️ Please upload at least one PDF first.")
            else:
                try:
                    with st.spinner("📖 Extracting text from PDFs…"):
                        pages, chunks = _process_uploads(uploaded_files, chunk_size, chunk_overlap)
                    st.session_state.pages           = pages
                    st.session_state.chunks          = chunks
                    st.session_state.processed_files = [f.name for f in uploaded_files]

                    with st.spinner("🧠 Building vector index…"):
                        st.session_state.vector_store = _build_vector_store(chunks)

                    for k in ("cached_summary", "cached_viva", "cached_gaps", "cached_litrev"):
                        st.session_state[k] = {}
                    st.session_state.chat_history = []

                    st.success(f"✅ {len(pages)} pages → {len(chunks)} chunks → index ready.")
                    st.rerun()
                except Exception as exc:
                    logger.exception("Processing failed")
                    st.error(f"❌ {exc}")

        if st.session_state.processed_files:
            st.markdown("**Loaded papers:**")
            for name in st.session_state.processed_files:
                st.markdown(f"📄 `{name}`")

    return uploaded_files, model, chunk_size, chunk_overlap, top_k


# ── Status bar ─────────────────────────────────────────────────────────────────
def _render_status_bar() -> None:
    pages  = st.session_state.pages
    chunks = st.session_state.chunks
    vs     = st.session_state.vector_store

    n_papers = len(set(p.source_id for p in pages)) if pages else 0
    n_pages  = len(pages)
    n_chunks = len(chunks)
    idx_lbl  = "Ready ✅" if (vs and vs.is_ready) else "Not built"

    st.markdown(f"""
    <div class="metric-row">
      <div class="metric-card"><div class="val">{n_papers}</div><div class="lbl">Papers loaded</div></div>
      <div class="metric-card"><div class="val">{n_pages}</div><div class="lbl">Pages extracted</div></div>
      <div class="metric-card"><div class="val">{n_chunks}</div><div class="lbl">Chunks indexed</div></div>
      <div class="metric-card"><div class="val" style="font-size:16px">{idx_lbl}</div><div class="lbl">Vector index</div></div>
    </div>
    """, unsafe_allow_html=True)


# ── Tabs ───────────────────────────────────────────────────────────────────────
def _tab_summary(model: str) -> None:
    st.markdown('<div class="tab-header">📋 Summary</div>', unsafe_allow_html=True)
    st.markdown('<div class="tab-sub">Structured overview: objectives, methodology, results, and contributions.</div>', unsafe_allow_html=True)
    if not _require_papers():
        return
    cache_key = _file_set_key()
    if cache_key in st.session_state.cached_summary:
        st.markdown(st.session_state.cached_summary[cache_key])
        if st.button("🔄 Regenerate summary"):
            del st.session_state.cached_summary[cache_key]
            st.rerun()
    else:
        if st.button("✨ Generate Structured Summary", type="primary"):
            try:
                with st.spinner("Generating summary…"):
                    result = summarize_paper(st.session_state.pages, model=model)
                st.session_state.cached_summary[cache_key] = result
                st.rerun()
            except Exception as exc:
                st.error(f"❌ {exc}")


def _tab_chat(model: str, top_k: int) -> None:
    st.markdown('<div class="tab-header">💬 Chat with Paper</div>', unsafe_allow_html=True)
    st.markdown('<div class="tab-sub">Ask questions — answers are grounded in the paper with page citations.</div>', unsafe_allow_html=True)
    vs = _require_index()

    st.markdown("#### 🎓 Tutor Agent")
    col1, col2 = st.columns([3, 1])
    with col1:
        concept = st.text_input("Concept to explain", placeholder="e.g. attention mechanism, BLEU score…")
    with col2:
        tutor_mode = st.radio("Level", ["Beginner", "Expert"], horizontal=True)
    if vs and st.button("📚 Explain Concept") and concept:
        try:
            with st.spinner("Preparing explanation…"):
                explanation = explain_concept(vs, concept, mode=tutor_mode, model=model)
            st.markdown(explanation)
        except Exception as exc:
            st.error(f"❌ {exc}")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.markdown("#### 💬 Chat History")

    for q_text, a_text, sources in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(q_text)
        with st.chat_message("assistant"):
            st.markdown(a_text)
            with st.expander(f"📎 {len(sources)} source chunk(s) used"):
                for r in sources:
                    c = r.chunk
                    st.markdown(f"**{c.source_id}** — page {c.page_number}, chunk {c.chunk_index} _(score {r.score:.3f})_")
                    st.caption(c.text[:400] + "…" if len(c.text) > 400 else c.text)
                    st.divider()

    question = st.chat_input("Ask a question about the uploaded paper(s)…")
    if vs and question:
        try:
            engine = RagEngine(vs, model=model)
            with st.spinner("Retrieving evidence and generating answer…"):
                rag_answer = engine.answer(question, top_k=top_k)
            st.session_state.chat_history.append((question, rag_answer.answer, rag_answer.sources))
            st.rerun()
        except Exception as exc:
            st.error(f"❌ {exc}")

    if st.session_state.chat_history:
        if st.button("🗑️ Clear chat history"):
            st.session_state.chat_history = []
            st.rerun()


def _tab_viva(model: str) -> None:
    st.markdown('<div class="tab-header">🎤 Viva Preparation</div>', unsafe_allow_html=True)
    st.markdown('<div class="tab-sub">15 graded viva questions (basic → intermediate → advanced) with model answers.</div>', unsafe_allow_html=True)
    if not _require_papers():
        return
    cache_key = _file_set_key()
    if cache_key in st.session_state.cached_viva:
        st.markdown(st.session_state.cached_viva[cache_key])
        if st.button("🔄 Regenerate viva questions"):
            del st.session_state.cached_viva[cache_key]
            st.rerun()
    else:
        if st.button("✨ Generate Viva Questions", type="primary"):
            try:
                with st.spinner("Generating viva set…"):
                    result = generate_viva_questions(st.session_state.pages, model=model)
                st.session_state.cached_viva[cache_key] = result
                st.rerun()
            except Exception as exc:
                st.error(f"❌ {exc}")


def _tab_flashcards(model: str) -> None:
    st.markdown('<div class="tab-header">🃏 Flashcards</div>', unsafe_allow_html=True)
    st.markdown('<div class="tab-sub">15 Q&A flashcards for quick revision. Download as CSV for Anki.</div>', unsafe_allow_html=True)
    if not _require_papers():
        return

    cache_key = _file_set_key() + "_fc"
    raw_key   = cache_key + "_raw"
    cards = st.session_state.cached_summary.get(cache_key)
    raw   = st.session_state.cached_summary.get(raw_key)

    if cards is None:
        if st.button("✨ Generate Flashcards", type="primary"):
            try:
                with st.spinner("Generating flashcards…"):
                    raw   = generate_flashcards(st.session_state.pages, model=model)
                    cards = parse_flashcards(raw)
                    norm  = normalize_flashcard_csv(raw)
                st.session_state.cached_summary[cache_key] = cards
                st.session_state.cached_summary[raw_key]   = norm
                st.rerun()
            except Exception as exc:
                st.error(f"❌ {exc}")
        return

    col_dl, col_regen = st.columns([2, 1])
    with col_dl:
        norm_csv = st.session_state.cached_summary.get(raw_key, normalize_flashcard_csv(raw or ""))
        st.download_button("⬇️ Download CSV", data=norm_csv,
            file_name="researchgpt_flashcards.csv", mime="text/csv")
    with col_regen:
        if st.button("🔄 Regenerate"):
            for k in (cache_key, raw_key):
                st.session_state.cached_summary.pop(k, None)
            st.rerun()

    if cards:
        cards_html = '<div class="fc-grid">'
        for c in cards:
            cards_html += f"""
            <div class="fc-card">
              <div class="fc-q">Q: {c.question}</div>
              <div class="fc-a">A: {c.answer}</div>
              <div class="fc-p">{c.page_reference}</div>
            </div>"""
        cards_html += "</div>"
        st.markdown(cards_html, unsafe_allow_html=True)
    else:
        st.warning("Flashcards could not be parsed. Showing raw output:")
        st.code(raw)


def _tab_gaps(model: str) -> None:
    st.markdown('<div class="tab-header">🔍 Research Gaps</div>', unsafe_allow_html=True)
    st.markdown('<div class="tab-sub">Limitations, open problems, and M.Tech/MCA extension ideas.</div>', unsafe_allow_html=True)
    if not _require_papers():
        return
    cache_key = _file_set_key()
    if cache_key in st.session_state.cached_gaps:
        st.markdown(st.session_state.cached_gaps[cache_key])
        if st.button("🔄 Regenerate gap analysis"):
            del st.session_state.cached_gaps[cache_key]
            st.rerun()
    else:
        if st.button("✨ Detect Research Gaps", type="primary"):
            try:
                with st.spinner("Analyzing limitations and opportunities…"):
                    result = detect_research_gaps(st.session_state.pages, model=model)
                st.session_state.cached_gaps[cache_key] = result
                st.rerun()
            except Exception as exc:
                st.error(f"❌ {exc}")


def _tab_literature(model: str) -> None:
    st.markdown('<div class="tab-header">📚 Literature Review</div>', unsafe_allow_html=True)
    st.markdown('<div class="tab-sub">Compare multiple papers and generate a structured comparative review.</div>', unsafe_allow_html=True)
    if not _require_papers():
        return
    n_papers = len(set(p.source_id for p in st.session_state.pages))
    if n_papers < 2:
        st.info("ℹ️ Upload **two or more** papers for a comparative literature review.")
        return
    cache_key = _file_set_key()
    if cache_key in st.session_state.cached_litrev:
        st.markdown(st.session_state.cached_litrev[cache_key])
        if st.button("🔄 Regenerate literature review"):
            del st.session_state.cached_litrev[cache_key]
            st.rerun()
    else:
        st.info(f"✅ {n_papers} papers loaded and ready to compare.")
        if st.button("✨ Generate Literature Review", type="primary"):
            try:
                with st.spinner("Comparing papers and writing review…"):
                    result = generate_literature_review(st.session_state.pages, model=model)
                st.session_state.cached_litrev[cache_key] = result
                st.rerun()
            except Exception as exc:
                st.error(f"❌ {exc}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    ensure_directories()
    _init_state()

    uploaded_files, model, chunk_size, chunk_overlap, top_k = _render_sidebar()

    st.markdown("# 🔬 ResearchGPT")
    st.markdown("**Local AI research assistant** · powered by Ollama · no data leaves your machine")
    st.divider()

    _render_status_bar()

    if not st.session_state.pages:
        st.markdown("### 👋 Getting started")
        st.markdown("""
1. Make sure **Ollama is running** and you have pulled a model — e.g. `ollama pull gemma4`
2. Upload one or more PDF research papers using the **sidebar on the left**
3. Click **🚀 Process & Index PDFs** in the sidebar
4. Use the tabs below to summarise, chat, generate viva questions, flashcards, and more
        """)
        return

    tabs = st.tabs(["📋 Summary", "💬 Chat", "🎤 Viva", "🃏 Flashcards", "🔍 Gaps", "📚 Literature Review"])
    with tabs[0]: _tab_summary(model)
    with tabs[1]: _tab_chat(model, top_k)
    with tabs[2]: _tab_viva(model)
    with tabs[3]: _tab_flashcards(model)
    with tabs[4]: _tab_gaps(model)
    with tabs[5]: _tab_literature(model)


if __name__ == "__main__":
    main()