"""Streamlit chat UI for the Resume Coach agent.

Run locally:  streamlit run app.py
Deploy:       Streamlit Community Cloud, main file = app.py,
              with GEMINI_API_KEY set in the app's Secrets.
"""

import os
import tempfile
import uuid
from io import BytesIO
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import Store, build_agent, extract_text, no_pictures, render_docx, _as_text

st.set_page_config(page_title="Resume Coach", page_icon="📄", layout="centered")


def _resolve_api_key() -> str | None:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except FileNotFoundError:
        pass
    if os.getenv("GEMINI_API_KEY"):
        return os.getenv("GEMINI_API_KEY")
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.strip().startswith("GEMINI_API_KEY"):
                return line.split("=", 1)[1].strip().strip("'\"")
    return None


api_key = _resolve_api_key()
if not api_key:
    st.error(
        "GEMINI_API_KEY is not configured. Add it to the app's Secrets on "
        "Streamlit Cloud, or to a local `.env` file. Free key: "
        "https://aistudio.google.com/apikey"
    )
    st.stop()
os.environ["GEMINI_API_KEY"] = api_key

if "store" not in st.session_state:
    st.session_state.store = Store()
    st.session_state.agent = build_agent(st.session_state.store)
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.ingested_files = set()

store: Store = st.session_state.store


# --- Sidebar: uploads and status ---

with st.sidebar:
    st.title("📄 Resume Coach")
    st.caption("Upload your resume, share a job posting, and chat to tailor it.")

    uploaded = st.file_uploader("Resume (PDF, DOCX, or TXT)", type=["pdf", "docx", "txt"])
    if uploaded is not None:
        file_key = f"{uploaded.name}:{uploaded.size}"
        if file_key not in st.session_state.ingested_files:
            suffix = Path(uploaded.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name
            try:
                text = extract_text(tmp_path)
            finally:
                os.unlink(tmp_path)
            if text.startswith("[ERROR"):
                st.error(text)
            else:
                store.put("resume_raw", text)
                st.session_state.ingested_files.add(file_key)
                st.session_state.messages.append(
                    {"role": "assistant",
                     "content": f"Resume **{uploaded.name}** loaded ({len(text):,} chars). "
                                "Now share the job posting — paste a URL or the text itself."}
                )

    st.divider()
    st.markdown("**Progress**")
    steps = [("Resume", "resume_raw"), ("Job posting", "jd_raw"), ("Optimized draft", "draft")]
    for label, key in steps:
        st.markdown(("✅ " if store.has(key) else "◻️ ") + label)

    if store.has("draft"):
        buf = BytesIO()
        render_docx(store.get("draft").model_dump(), buf)
        st.download_button(
            "⬇️ Download optimized resume (.docx)",
            data=buf.getvalue(),
            file_name="optimized_resume.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )


# --- Chat history ---

if not st.session_state.messages:
    st.session_state.messages.append(
        {"role": "assistant",
         "content": "Hi! I tailor resumes to job postings without inventing anything. "
                    "Upload your resume in the sidebar (or paste it here), then share "
                    "the job posting as a link or text."}
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(no_pictures(msg["content"]))


# --- Chat input ---

if user_input := st.chat_input("Message Resume Coach…"):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(no_pictures(user_input))

    with st.chat_message("assistant"):
        final = None
        try:
            with st.status("Thinking…", expanded=False) as status:
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                # The sidebar uploads bypass the agent's tools, so tell it what
                # is already in the store — otherwise it re-asks for the resume.
                store.typed += user_input + "\n"
                state_note = (
                    "[session state — do not mention this note: "
                    f"resume {'LOADED' if store.has('resume_raw') else 'not loaded'}; "
                    f"job posting {'LOADED' if store.has('jd_raw') else 'not loaded'}; "
                    f"optimized draft {'READY' if store.has('draft') else 'not created yet'}]\n\n"
                )
                for step in st.session_state.agent.stream(
                    {"messages": [HumanMessage(content=state_note + user_input)]},
                    config,
                    stream_mode="values",
                ):
                    msg = step["messages"][-1]
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        for tc in msg.tool_calls:
                            status.update(label=f"Running `{tc['name']}`…")
                            st.write(f"🔧 `{tc['name']}`")
                    elif isinstance(msg, ToolMessage):
                        snippet = str(msg.content).splitlines()[0][:100]
                        st.write(f"↳ {no_pictures(snippet)}")
                    elif isinstance(msg, AIMessage) and msg.content:
                        final = _as_text(msg.content)
                status.update(label="Done", state="complete")
        except Exception as e:
            st.error(no_pictures(f"Something went wrong: {e}"))
            final = None

        if final:
            st.markdown(no_pictures(final))
            st.session_state.messages.append({"role": "assistant", "content": final})
            # refresh sidebar progress/download without waiting for next interaction
            st.rerun()
