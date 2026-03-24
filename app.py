import streamlit as st
from rag_pipeline import index_document, search, generate_answer, clear_database
import uuid
import time

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinanceGPT",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS — dark financial terminal aesthetic ────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

/* ── Root palette ── */
:root {
    --bg:        #0a0d12;
    --surface:   #111620;
    --border:    #1e2535;
    --gold:      #c9a84c;
    --gold-dim:  #8a6e30;
    --text:      #d4dae8;
    --text-dim:  #5a6478;
    --green:     #2ecc71;
    --red:       #e74c3c;
    --blue:      #4a9eff;
}

/* ── Global resets ── */
html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'IBM Plex Sans', sans-serif;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 3rem; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .block-container { padding: 1.5rem 1.2rem; }

/* ── Top wordmark ── */
.wordmark {
    font-family: 'Playfair Display', serif;
    font-size: 2.6rem;
    color: var(--gold);
    letter-spacing: -0.02em;
    line-height: 1;
    margin-bottom: 0.15rem;
}
.tagline {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: var(--text-dim);
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin-bottom: 2rem;
}

/* ── Divider ── */
.gold-line {
    height: 1px;
    background: linear-gradient(90deg, var(--gold), transparent);
    margin: 1.4rem 0;
}

/* ── Sidebar section label ── */
.section-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--gold-dim);
    margin-bottom: 0.8rem;
}

/* ── Metric cards ── */
.metric-row {
    display: flex;
    gap: 0.8rem;
    margin-top: 1rem;
}
.metric-card {
    flex: 1;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.75rem 0.9rem;
}
.metric-card .val {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.5rem;
    color: var(--gold);
    font-weight: 500;
}
.metric-card .lbl {
    font-size: 0.65rem;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 0.12em;
}

/* ── Answer card ── */
.answer-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--gold);
    border-radius: 8px;
    padding: 1.4rem 1.6rem;
    margin: 1.2rem 0;
}
.answer-card .answer-text {
    font-size: 1.2rem;
    font-weight: 400;
    color: var(--text);
    line-height: 1.65;
}
.answer-card .fallback-text {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.85rem;
    color: var(--text-dim);
    line-height: 1.6;
}

/* ── Confidence bar ── */
.conf-row {
    display: flex;
    align-items: center;
    gap: 0.9rem;
    margin-top: 1rem;
}
.conf-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 0.12em;
    white-space: nowrap;
}
.conf-track {
    flex: 1;
    height: 4px;
    background: var(--border);
    border-radius: 2px;
    overflow: hidden;
}
.conf-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 0.6s ease;
}
.conf-pct {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    font-weight: 500;
    white-space: nowrap;
}

/* ── Source chunks ── */
.source-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--text-dim);
    margin: 2rem 0 0.8rem;
}
.source-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.7rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    color: var(--text-dim);
    line-height: 1.7;
}
.source-card .source-tag {
    font-size: 0.62rem;
    color: var(--gold-dim);
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}

/* ── Query history pill ── */
.history-item {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    color: var(--text-dim);
    padding: 0.35rem 0.7rem;
    border: 1px solid var(--border);
    border-radius: 4px;
    margin-bottom: 0.4rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* ── Streamlit widget overrides ── */
.stTextInput > div > div > input {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    color: var(--text) !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 0.9rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 2px rgba(201,168,76,0.15) !important;
}
.stButton > button {
    background: transparent !important;
    border: 1px solid var(--gold-dim) !important;
    color: var(--gold) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    border-radius: 4px !important;
    padding: 0.45rem 1rem !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: rgba(201,168,76,0.08) !important;
    border-color: var(--gold) !important;
}
.stFileUploader {
    background: var(--surface) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 6px !important;
}
.stSpinner > div { border-top-color: var(--gold) !important; }
.stExpander {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
}

/* ── Status badge ── */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    padding: 0.3rem 0.65rem;
    border-radius: 3px;
    margin-bottom: 1rem;
}
.status-badge.ready { background: rgba(46,204,113,0.1); color: var(--green); border: 1px solid rgba(46,204,113,0.25); }
.status-badge.idle  { background: rgba(90,100,120,0.15); color: var(--text-dim); border: 1px solid var(--border); }

/* ── Timing chip ── */
.timing {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.67rem;
    color: var(--text-dim);
    margin-top: 0.6rem;
    letter-spacing: 0.08em;
}
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("doc_processed", False),
    ("doc_count", 0),
    ("total_chunks", 0),
    ("query_history", []),
    ("last_result", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="wordmark">◈ FinanceGPT</div>', unsafe_allow_html=True)
    st.markdown('<div class="tagline">AI-powered document intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="gold-line"></div>', unsafe_allow_html=True)

    # Status badge
    if st.session_state.doc_processed:
        st.markdown('<div class="status-badge ready">● System ready</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-badge idle">○ Awaiting document</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">Upload Document</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("", type="pdf", label_visibility="collapsed")

    col1, col2 = st.columns(2)
    with col1:
        process_btn = st.button("Process", use_container_width=True)
    with col2:
        clear_btn = st.button("Clear DB", use_container_width=True)

    if uploaded_file and process_btn:
        with st.spinner("Indexing..."):
            doc_id = str(uuid.uuid4())
            num_chunks = index_document(uploaded_file, doc_id)
            if num_chunks > 0:
                st.session_state.doc_processed = True
                st.session_state.doc_count += 1
                st.session_state.total_chunks += num_chunks
                st.success(f"{num_chunks:,} chunks indexed")
            else:
                st.error("No text extracted. Check PDF format.")

    if clear_btn:
        clear_database()
        st.session_state.doc_processed = False
        st.session_state.doc_count = 0
        st.session_state.total_chunks = 0
        st.session_state.query_history = []
        st.session_state.last_result = None
        st.success("Database cleared")

    st.markdown('<div class="gold-line"></div>', unsafe_allow_html=True)

    # Metrics
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="val">{st.session_state.doc_count}</div>
            <div class="lbl">Docs</div>
        </div>
        <div class="metric-card">
            <div class="val">{st.session_state.total_chunks:,}</div>
            <div class="lbl">Chunks</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Query history
    if st.session_state.query_history:
        st.markdown('<div class="gold-line"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Recent Queries</div>', unsafe_allow_html=True)
        for q in reversed(st.session_state.query_history[-5:]):
            st.markdown(f'<div class="history-item">› {q}</div>', unsafe_allow_html=True)


# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom:0.3rem;">
    <span style="font-family:'Playfair Display',serif;font-size:1.9rem;color:#c9a84c;">Document Intelligence</span>
</div>
<div style="font-family:'IBM Plex Mono',monospace;font-size:0.7rem;color:#5a6478;letter-spacing:0.18em;text-transform:uppercase;margin-bottom:1.8rem;">
    Semantic search · Source attribution · Confidence scoring
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="gold-line"></div>', unsafe_allow_html=True)

# Example questions
if not st.session_state.doc_processed:
    st.markdown("""
    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;color:#5a6478;margin:1.5rem 0 0.6rem;text-transform:uppercase;letter-spacing:0.14em;">
        Example questions you can ask
    </div>
    """, unsafe_allow_html=True)
    for ex in [
        "What was the total revenue for the fiscal year?",
        "Who is the CEO and what is their compensation?",
        "What are the key risk factors mentioned?",
        "What were the operating expenses?",
        "Summarize the management discussion section.",
    ]:
        st.markdown(f'<div class="history-item" style="max-width:480px;">{ex}</div>', unsafe_allow_html=True)

# Query input
query = st.text_input(
    "",
    placeholder="Ask a question about your financial document…",
    disabled=not st.session_state.doc_processed,
    label_visibility="collapsed"
)

# ── Answer rendering ──────────────────────────────────────────────────────────
if query and st.session_state.doc_processed:
    # Track history (avoid duplicates)
    if not st.session_state.query_history or st.session_state.query_history[-1] != query:
        st.session_state.query_history.append(query)

    with st.spinner("Searching document…"):
        t0 = time.time()
        relevant_chunks, metadatas = search(query, top_k=5)
        result = generate_answer(query, relevant_chunks)
        elapsed = time.time() - t0

    st.session_state.last_result = {
        "query": query,
        "result": result,
        "chunks": relevant_chunks,
        "metadatas": metadatas,
        "elapsed": elapsed,
    }

# Render last result (persists across reruns)
if st.session_state.last_result:
    data = st.session_state.last_result
    result = data["result"]

    # Confidence bar color
    conf = result["confidence"]
    if conf >= 0.6:
        bar_color, pct_color = "#2ecc71", "#2ecc71"
    elif conf >= 0.25:
        bar_color, pct_color = "#c9a84c", "#c9a84c"
    else:
        bar_color, pct_color = "#e74c3c", "#e74c3c"

    bar_width = f"{min(int(conf * 100), 100)}%"
    pct_display = f"{conf * 100:.1f}%" if result["found"] else "—"

    # Answer card
    if result["found"]:
        answer_html = f'<div class="answer-text">{result["answer"]}</div>'
    else:
        answer_html = f'<div class="fallback-text">{result["answer"]}</div>'

    st.markdown(f"""
    <div class="answer-card">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.63rem;color:var(--gold-dim);
                    letter-spacing:0.16em;text-transform:uppercase;margin-bottom:0.8rem;">
            Answer
        </div>
        {answer_html}
        <div class="conf-row">
            <div class="conf-label">Confidence</div>
            <div class="conf-track">
                <div class="conf-fill" style="width:{bar_width};background:{bar_color};"></div>
            </div>
            <div class="conf-pct" style="color:{pct_color};">{pct_display}</div>
        </div>
    </div>
    <div class="timing">⚡ {data['elapsed']:.2f}s &nbsp;·&nbsp; {len(data['chunks'])} sources retrieved</div>
    """, unsafe_allow_html=True)

    # Source chunks
    if data["chunks"]:
        st.markdown('<div class="source-header">Source References</div>', unsafe_allow_html=True)
        for i, (chunk, meta) in enumerate(zip(data["chunks"], data["metadatas"])):
            page_label = f"Page {meta.get('page_num', '?')}" if meta else f"Chunk {i + 1}"
            preview = chunk[:280].strip()
            if len(chunk) > 280:
                preview += "…"
            with st.expander(f"Reference {i + 1}  ·  {page_label}"):
                st.markdown(f'<div class="source-card"><div class="source-tag">{page_label}</div>{preview}</div>',
                            unsafe_allow_html=True)