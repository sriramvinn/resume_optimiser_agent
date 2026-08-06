# Streamlit Deployment of Resume Coach — Design

**Date:** 2026-08-06
**Status:** Approved (chat UI, Streamlit Community Cloud)

## Goal

Deploy the LangGraph + Gemini resume-optimization agent (`agent.py`) as a
lightweight web app on Streamlit Community Cloud, keeping the full chat
experience (ask questions, revise sections) rather than a one-shot form.

## Decisions

- **Framework:** Streamlit — chat primitives, file upload, and download map
  directly onto the agent's workflow; pure Python; free hosting.
- **UI style:** chat interface (`st.chat_message` / `st.chat_input`) with a
  sidebar for resume upload, progress checklist, and .docx download.
- **Hosting:** Streamlit Community Cloud from a GitHub repo, `app.py` as the
  entry point, `GEMINI_API_KEY` in the app's Secrets.

## Architecture

- `agent.py` stays the engine. The module-level `STORE` global was replaced by
  a `make_tools(store)` factory so each web session gets isolated state — on
  Community Cloud all visitors share one Python process. `build_agent(store)`
  accepts a store; the CLI (`main()`) still works and creates its own.
- `app.py` is a thin Streamlit layer. Per-session state in `st.session_state`:
  one `Store`, one compiled agent, a UUID thread id, and message history.
- Sidebar uploads are ingested directly into the store (temp file →
  `extract_text`). Because that bypasses the agent's tools, each user message
  is prefixed with a hidden `[session state …]` note so the LLM knows what is
  already loaded.
- The download button renders the draft with `render_docx` into a `BytesIO`
  buffer — no files left on the server.
- API key resolution order: `st.secrets` → environment → local `.env`.

## Error handling

- Tool-level failures (bad file, blocked URL) surface as chat text via the
  existing `[ERROR …]` string convention.
- Agent/LLM exceptions are caught and shown with `st.error`; the session
  survives.

## Known limitations

- One shared Gemini key pays for all visitors on the public URL.
- LinkedIn frequently blocks scraping from cloud IPs; pasting the JD text is
  the fallback (works locally).

## Testing

Verified store isolation between two `make_tools` instances, headless server
start, and a live browser session (upload + job-URL scrape) before deploy.
