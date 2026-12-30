"""Streamlit front end for DocuMind. Run: streamlit run app.py"""
from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from src.citations import badge_citations, escape_markdown, shrink_headings, used_references
from src.ingest import (
    SUPPORTED_EXTENSIONS,
    IMAGE_EXTENSIONS,
    DocumentStore,
    build_embeddings,
    build_ocr,
)
from src.rag_chain import (
    ConfigError,
    REFUSAL,
    apply_guardrails,
    build_llm,
    condense_question,
    describe_image,
    is_overview_question,
    stream_answer,
    strip_images,
)
from src.retriever import HybridRetriever
from src.theme import DARK_CSS

APP_NAME = "DocuMind"
NO_DOCUMENTS = "I don't have any documents yet. Press **+** in the message bar below to add one."
FILE_TYPES = sorted(e.lstrip(".") for e in SUPPORTED_EXTENSIONS)
STARTERS = {
    "📝 Summarize": "Summarize my documents.",
    "🔑 Key points": "What are the key points in my documents?",
    "🧒 Explain simply": "Give me an overview of my documents in very simple words.",
    "❓ Quiz me": (
        "Quiz me: write 5 questions about my documents, then an answer key "
        "that cites the source of each answer."
    ),
}
FOLLOW_UPS = {
    "🔍 Tell me more": "Tell me more about that, with more detail.",
    "🧒 Simpler": "Explain that again in very simple words.",
    "📋 As bullet points": "Put that into short bullet points.",
}

st.set_page_config(page_title=APP_NAME, page_icon="🧠", layout="wide")
load_dotenv(override=True)


@st.cache_resource(show_spinner="Loading the embedding model (first run downloads it)...")
def get_backend() -> tuple[DocumentStore, HybridRetriever]:
    store = DocumentStore(build_embeddings(), "./chroma_db")
    return store, HybridRetriever(store)


@st.cache_resource(show_spinner="Loading EasyOCR (first run downloads its models)...")
def get_ocr():
    return build_ocr()


def init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("reports", [])
    st.session_state.setdefault("processed", set())
    st.session_state.setdefault("pending", "")


def ask(question: str) -> None:
    """Button callback: queue a question for this run."""
    st.session_state.pending = question


def remove_file(store: DocumentStore, name: str) -> None:
    store.delete_file(name)
    st.session_state.reports = []


def index_files(store: DocumentStore, files: list, size: int, overlap: int, use_vision: bool) -> None:
    """Ingest each uploaded file and remember a per-file report."""
    ocr = None
    if any(f.name.lower().endswith(tuple(IMAGE_EXTENSIONS)) for f in files):
        try:
            ocr = get_ocr()
        except Exception as exc:
            st.sidebar.warning(f"EasyOCR could not be loaded: {exc}")
    reports = []
    progress = st.progress(0.0, text="Reading your files...")
    for number, file in enumerate(files, start=1):
        progress.progress((number - 1) / len(files), text=f"Reading {file.name}...")
        reports.append(
            store.ingest(
                file.name, file.getvalue(), size, overlap, ocr,
                describe_image if use_vision else None,
            )
        )
    progress.empty()
    st.session_state.reports = reports


def render_sidebar(store: DocumentStore) -> tuple[int, str, Any]:
    """Draw all controls. Returns (top_k, answer_length, export button placeholder)."""
    with st.sidebar:
        st.toggle("🌙 Dark mode", key="dark")
        with st.expander("❔ How to use"):
            st.markdown(
                "1. Press **+** and choose a file.\n"
                "2. Ask a question, or tap a suggestion.\n"
                "3. Check the small grey tags to see the source."
            )
        st.header("📁 Your files")
        files = st.file_uploader(
            "Drop files here. They are read automatically.",
            type=FILE_TYPES,
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
        )
        status = st.container()  # progress and results appear right under the uploader

        length = st.radio(
            "Answer length", ["Short", "Detailed", "Very detailed"], index=1
        )

        with st.expander("⚙️ Advanced settings"):
            top_k = st.slider("top_k (passages per answer)", 1, 10, 5)
            size = st.slider("chunk_size (characters)", 200, 2000, 1000, step=50)
            overlap = st.slider("chunk_overlap (characters)", 0, 500, 200, step=10)
            if overlap >= size:
                overlap = size // 5
                st.warning(f"Overlap must be smaller than chunk size. Using {overlap}.")
            use_vision = st.checkbox(
                "Read charts and diagrams with Gemini",
                help="Used only when OCR finds almost no text. The image is sent to Google.",
            )
            reprocess = st.button("Re-read files with these settings", disabled=not files)
        st.session_state.ingest_options = (size, overlap, use_vision)

        fresh = [f for f in files or [] if reprocess or f.file_id not in st.session_state.processed]
        if fresh:
            with status:
                index_files(store, fresh, size, overlap, use_vision)
            st.session_state.processed.update(f.file_id for f in fresh)

        with status:
            show_reports()

        st.header("📚 Library")
        names, total = store.stats()
        for name in names:
            label, button = st.columns([5, 1], vertical_alignment="center")
            label.markdown(f"📄 {escape_markdown(name)}")
            button.button(
                "", key=f"del_{name}", help="Remove this file", icon=":material/delete:",
                on_click=remove_file, args=(store, name),
            )
        st.caption(f"{len(names)} file(s), {total} chunk(s)" if names else "Empty so far.")

        if len(names) > 1:
            # Drop selections that point at files which have since been removed.
            chosen = st.session_state.get("only", [])
            st.session_state.only = [n for n in chosen if n in names]
            st.pills("Search only in (none = all)", names, selection_mode="multi", key="only")
        else:
            st.session_state.only = []

        with st.popover("Clear Database", width="stretch"):
            st.write("This deletes every indexed chunk.")
            if st.button("Yes, delete everything"):
                store.clear()
                st.session_state.reports = []
                st.session_state.processed = set()
                st.session_state.uploader_key += 1
                st.rerun()

        if st.button("New chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()
        export_slot = st.empty()  # filled at the end so it includes the newest answer
    return top_k, length, export_slot


def show_reports() -> None:
    for report in st.session_state.reports:
        show = {"error": st.error, "skipped": st.info}.get(report.status, st.success)
        show(f"**{escape_markdown(report.filename)}**: {report.message}")
        for warning in report.warnings:
            st.warning(warning)


def render_welcome(has_documents: bool) -> None:
    """Beginner-friendly start screen with one-click starter questions."""
    steps = [
        ("1️⃣ Add a file", "Press **+** in the message bar, or drop files in the sidebar."),
        ("2️⃣ Ask anything", "Type your question in everyday words."),
        ("3️⃣ Check the source", "Small grey tags show where each fact came from."),
    ]
    for number, (column, (title, text)) in enumerate(zip(st.columns(3), steps)):
        with column.container(border=True, height="stretch", key=f"card{number}"):
            st.markdown(f"**{title}**")
            st.caption(text)
    if not has_documents:
        st.info("👇 Start by pressing **+** below and choosing a PDF, text file or photo.")
        return
    st.markdown("**✅ Your files are ready. Try one of these:**")
    for column, (label, question) in zip(st.columns(len(STARTERS)), STARTERS.items()):
        column.button(label, width="stretch", on_click=ask, args=(question,))


def render_answer(target: Any, message: dict[str, Any]) -> None:
    """Answer text with small citation badges, then the matching source lines in small type."""
    target.markdown(badge_citations(shrink_headings(message["content"])))
    references = used_references(message["content"], message.get("sources", []))
    if not references:
        return
    st.divider()
    st.caption("References (closest matching line in each source)")
    for citation, line in references:
        quote = f" :small[:gray[“{escape_markdown(line)}”]]" if line else ""
        st.markdown(badge_citations(citation) + quote)


def render_sources(message: dict[str, Any]) -> None:
    with st.expander("View Retrieved Sources"):
        if message.get("query"):
            st.caption("Searched for:")
            st.text(message["query"])
        if not message["sources"]:
            st.write("No chunks were retrieved for this message.")
        for number, source in enumerate(message["sources"], start=1):
            st.markdown(f"**{number}.** {badge_citations(source['citation'])}")
            detail = source["method"]
            if source["score"]:
                detail += f" | RRF score {source['score']:.4f}"
            if source["semantic_rank"]:
                detail += f" | cosine {source['similarity']:.3f} (rank {source['semantic_rank']})"
            if source["keyword_rank"]:
                detail += f" | BM25 {source['bm25_score']:.2f} (rank {source['keyword_rank']})"
            st.caption(detail)
            st.caption(escape_markdown(source["text"]).replace("\n", "  \n"))
            st.json(source["metadata"], expanded=False)


def render_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.info(message["content"])
        elif message["role"] == "assistant":
            render_answer(st.empty().container(), message)
        else:
            st.markdown(escape_markdown(message["content"]))
        if message.get("warning"):
            st.warning(message["warning"])
        if message["role"] == "assistant":
            render_sources(message)


def answer(question: str, retriever: HybridRetriever, top_k: int, length: str) -> dict[str, Any]:
    """Retrieve, stream and verify one answer inside the current chat bubble."""
    reply: dict[str, Any] = {"role": "assistant", "content": "", "sources": [], "warning": ""}
    placeholder = st.empty()

    def fail(text: str) -> dict[str, Any]:
        placeholder.error(text)
        reply.update(content=text, error=True)
        return reply

    if retriever.store.stats()[1] == 0:
        placeholder.info(NO_DOCUMENTS)
        reply.update(content=NO_DOCUMENTS, error=True)
        return reply

    llm, config_problem = None, ""
    try:
        llm = build_llm()
    except ConfigError as exc:
        config_problem = str(exc)
    except Exception as exc:
        config_problem = f"Could not create the language model: {exc}"

    history = st.session_state.messages[:-1]  # everything before this question
    placeholder.markdown("_Searching your documents..._")
    query = condense_question(llm, question, history) if llm else question
    try:
        only = st.session_state.get("only") or None
        if is_overview_question(question):
            chunks = retriever.overview(max(top_k, 12), only)
        else:
            chunks = retriever.retrieve(query, top_k, only)
    except Exception as exc:
        return fail(f"Retrieval failed: {exc}")
    reply["sources"] = [c.to_dict() for c in chunks]
    if query != question:
        reply["query"] = query
    if llm is None:
        return fail(f"{config_problem} Retrieved passages are shown below.")

    draft = ""
    try:
        for token in stream_answer(llm, question, chunks, history, length):
            draft += token
            placeholder.markdown(badge_citations(shrink_headings(strip_images(draft))) + " ▌")
    except Exception as exc:
        return fail(f"The language model request failed: {exc}")
    reply["content"], reply["warning"] = apply_guardrails(draft, chunks)
    render_answer(placeholder.container(), reply)
    if reply["warning"]:
        st.warning(reply["warning"])
    return reply


def chat_to_markdown(messages: list[dict[str, Any]]) -> str:
    lines = [f"# {APP_NAME} chat", f"_Exported {datetime.now():%Y-%m-%d %H:%M}_", ""]
    for message in messages:
        speaker = "You" if message["role"] == "user" else "Assistant"
        lines += [f"## {speaker}", "", message["content"], ""]
        if message.get("warning"):
            lines += [f"> Warning: {message['warning']}", ""]
        if message.get("sources"):
            lines += ["**Retrieved sources:**", ""]
            lines += [
                f"- {s['citation']}: {s['method']}, score {s['score']:.4f}, "
                f"chunk `{s['metadata']['chunk_id']}`"
                for s in message["sources"]
            ]
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    init_state()
    st.title("🧠 :violet[DocuMind]")
    st.markdown("Ask your documents anything. Every answer shows where it came from.")
    try:
        store, retriever = get_backend()
    except Exception as exc:
        st.error(
            f"Could not start the search engine: {exc}\n\n"
            "The first run needs internet access to download the embedding model."
        )
        st.stop()

    if st.session_state.get("dark"):
        st.markdown(DARK_CSS, unsafe_allow_html=True)  # fixed CSS, no user content
    top_k, length, export_slot = render_sidebar(store)
    try:
        build_llm()
    except Exception as exc:
        st.warning(f"⚠️ {exc} You can still add files.")

    prompt = st.chat_input(
        "Press + to add a file, then ask a question",
        accept_file="multiple",
        file_type=FILE_TYPES,
    )
    question = st.session_state.pending or (prompt.text.strip() if prompt else "")
    st.session_state.pending = ""
    if prompt and prompt.files:
        index_files(store, prompt.files, *st.session_state.ingest_options)
        if not question:
            st.rerun()  # refresh the library and show the starter buttons

    if not st.session_state.messages and not question:
        render_welcome(store.stats()[1] > 0)
    for message in st.session_state.messages:
        render_message(message)

    if question:
        user = {"role": "user", "content": question}
        st.session_state.messages.append(user)
        render_message(user)
        with st.chat_message("assistant"):
            st.session_state.messages.append(answer(question, retriever, top_k, length))
        st.rerun()  # redraw with sources, follow-up buttons and an updated library

    last = st.session_state.messages[-1] if st.session_state.messages else None
    if last and last["role"] == "assistant" and not last.get("error") and last["content"] != REFUSAL:
        for column, (label, follow_up) in zip(st.columns(len(FOLLOW_UPS)), FOLLOW_UPS.items()):
            column.button(label, width="stretch", on_click=ask, args=(follow_up,))

    export_slot.download_button(
        "Download Chat (.md)",
        data=chat_to_markdown(st.session_state.messages),
        file_name="documind_chat.md",
        mime="text/markdown",
        disabled=not st.session_state.messages,
        on_click="ignore",
        width="stretch",
    )


main()

