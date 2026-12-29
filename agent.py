import json
import os
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

MODEL = "gemini-2.5-flash"

class Requirement(BaseModel):
    text: str
    category: str = Field(description="hard_skill | soft_skill | responsibility | qualification")
    priority: str = Field(description="must_have | nice_to_have")


class Requirements(BaseModel):
    role_title: str
    seniority: str
    requirements: list[Requirement]
    keywords: list[str] = Field(description="ATS-relevant keywords from the JD")


class ExperienceEntry(BaseModel):
    title: str
    company: str
    dates: str
    bullets: list[str]


class EducationEntry(BaseModel):
    degree: str
    school: str
    dates: str


class ResumeContent(BaseModel):
    name: str
    contact: str
    summary: str
    skills: list[str]
    experience: list[ExperienceEntry]
    education: list[EducationEntry]
    certifications: list[str]


class RequirementMatch(BaseModel):
    requirement: str
    status: str = Field(description="covered | partial | missing")
    evidence_refs: list[str] = Field(description="Which parts of the resume support this")
    notes: str


class KeywordPresence(BaseModel):
    keyword: str
    present: bool


class MatchReport(BaseModel):
    overall_score: int = Field(ge=0, le=100)
    matches: list[RequirementMatch]
    key_strengths: list[str]
    key_gaps: list[str]
    keyword_coverage: list[KeywordPresence]


class FabricationCheck(BaseModel):
    claim: str
    supported: bool
    evidence_ref: str = Field(description="Where in the evidence this comes from; empty if unsupported")


class VerifyLog(BaseModel):
    passed: bool
    checks: list[FabricationCheck]
    critique: str = Field(description="If not passed, what to change; else empty")


# --- Store ---

class Store:
    def __init__(self):
        self._data: dict[str, Any] = {}
        self.typed = ""  # everything the user wrote; the agent opens only links found here

    def put(self, name: str, value: Any) -> None:
        self._data[name] = value

    def get(self, name: str) -> Any:
        return self._data.get(name)

    def has(self, name: str) -> bool:
        return self._data.get(name) is not None

    def snapshot(self) -> dict[str, Any]:
        return {k: (v.model_dump() if isinstance(v, BaseModel) else v) for k, v in self._data.items()}


# --- Text extraction ---

def extract_text(source: str, allow_files: bool = True) -> str:
    source = source.strip()
    if source.startswith(("http://", "https://")):
        return _read_url(source)
    if not allow_files:
        return source
    path = Path(source)
    if path.exists():
        if path.suffix.lower() == ".pdf":
            return _read_pdf(path)
        if path.suffix.lower() == ".docx":
            return _read_docx(path)
        return path.read_text(encoding="utf-8", errors="ignore")
    return source


def _read_docx(path: Path) -> str:
    import docx
    doc = docx.Document(str(path))
    cells = [c.text for t in doc.tables for row in t.rows for c in row.cells]
    return "\n".join([p.text for p in doc.paragraphs] + cells).strip()


def _read_pdf(path: Path) -> str:
    try:
        import pdfplumber
    except ImportError:
        return "[ERROR: pip install pdfplumber to read PDFs]"
    out = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            out.append(page.extract_text() or "")
    return "\n".join(out).strip()


def _linkedin_job_id(url: str) -> str | None:
    import re
    from urllib.parse import urlparse, parse_qs
    if "linkedin.com" not in url:
        return None
    m = re.search(r"/jobs/(?:view|jobs-guest/jobs/api/jobPosting)/(\d+)", url)
    if m:
        return m.group(1)
    qs = parse_qs(urlparse(url).query)
    for key in ("currentJobId", "jobId"):
        if key in qs and qs[key][0].isdigit():
            return qs[key][0]
    return None


def _allowed(ip: str, port: int) -> bool:
    import ipaddress
    return ipaddress.ip_address(ip).is_global


def _get_public(url: str) -> str:
    """Fetch a page, checking the address of every connection before anything is sent."""
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3 import HTTPConnectionPool, HTTPSConnectionPool

    def checked(pool):
        class Connection(pool.ConnectionCls):
            def _new_conn(self):
                sock = super()._new_conn()
                if not _allowed(*sock.getpeername()[:2]):
                    sock.close()
                    raise ValueError("this link can't be opened")
                return sock
        return type("Checked" + pool.__name__, (pool,), {"ConnectionCls": Connection})

    adapter = HTTPAdapter()
    adapter.poolmanager.pool_classes_by_scheme = {
        "http": checked(HTTPConnectionPool), "https": checked(HTTPSConnectionPool)}
    with requests.Session() as session:
        session.trust_env = False
        session.max_redirects = 5
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session.get(url, timeout=(5, 30), headers={"User-Agent": "Mozilla/5.0"}).text


def _read_url(url: str) -> str:
    try:
        import requests
        from bs4 import BeautifulSoup
    except ImportError:
        return "[ERROR: pip install requests beautifulsoup4 to read URLs]"

    job_id = _linkedin_job_id(url)
    if job_id:
        url = f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{job_id}"

    try:
        html = _get_public(url)
    except Exception as e:
        return f"[ERROR fetching URL: {e}]"
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header"]):
        t.decompose()
    text = "\n".join(l.strip() for l in soup.get_text("\n").splitlines() if l.strip())
    if "linkedin.com" in url and len(text) < 500:
        return ("[NOTE: LinkedIn hides job text behind a login; little was scraped. "
                "Ask the user to paste the job description text.]\n" + text)
    return text


# --- Workflow steps ---

def _llm():
    return ChatGoogleGenerativeAI(model=MODEL, google_api_key=os.getenv("GEMINI_API_KEY"))


def extract_requirements(jd_text: str) -> Requirements:
    prompt = (
        "Extract structured requirements from this job description. Categorize each "
        "requirement, mark priority (must_have vs nice_to_have), and pull ATS keywords.\n\n"
        + jd_text
    )
    return _llm().with_structured_output(Requirements).invoke(prompt)


def extract_evidence(resume_text: str) -> ResumeContent:
    prompt = (
        "Extract this resume into structured form. Capture ONLY what is truthfully "
        "stated in the text — no inference or embellishment. This is the source of "
        "truth for later steps.\n\n"
        + resume_text
    )
    return _llm().with_structured_output(ResumeContent).invoke(prompt)


def match_requirements(reqs: Requirements, ev: ResumeContent) -> MatchReport:
    prompt = (
        "Compare the candidate's evidence to the job requirements. For each requirement, "
        "mark it covered/partial/missing and cite which parts of the resume support it. "
        "Also check each keyword for presence.\n\n"
        f"REQUIREMENTS:\n{reqs.model_dump_json(indent=2)}\n\n"
        f"EVIDENCE:\n{ev.model_dump_json(indent=2)}"
    )
    return _llm().with_structured_output(MatchReport).invoke(prompt)


def rewrite_resume(ev: ResumeContent, match: MatchReport, reqs: Requirements, critique: str = "") -> ResumeContent:
    critique_block = f"\n\nPREVIOUS DRAFT REJECTED. Fix these: {critique}" if critique else ""
    prompt = (
        "Write a tailored resume for this candidate targeting these requirements.\n\n"
        "RULES:\n"
        "- NEVER invent skills, roles, dates, employers, or achievements outside the evidence.\n"
        "- Reorder, rephrase, and emphasize existing evidence to align with requirements.\n"
        "- Include ATS keywords where they authentically apply.\n"
        "- Keep it ATS-friendly: plain formatting, standard sections.\n\n"
        f"EVIDENCE (source of truth — do not exceed):\n{ev.model_dump_json(indent=2)}\n\n"
        f"REQUIREMENTS to target:\n{reqs.model_dump_json(indent=2)}\n\n"
        f"GAP ANALYSIS to close:\n{match.model_dump_json(indent=2)}"
        f"{critique_block}"
    )
    return _llm().with_structured_output(ResumeContent).invoke(prompt)


def verify_prompt(draft_json: str, evidence_json: str) -> str:
    return (
        "Check this rewritten resume for FABRICATION only. A claim is unsupported ONLY if it "
        "invents facts not derivable from the evidence — e.g. a job title/employer/date/degree "
        "that isn't in the evidence, or a specific quantified achievement (numbers, percentages, "
        "team sizes) not present in the evidence.\n\n"
        "The following are ALLOWED and must NOT be flagged:\n"
        "- Rephrasing or reordering existing bullets\n"
        "- Using synonyms or stronger action verbs for the same activity\n"
        "- Adding ATS keywords that are truly implied by the evidence\n"
        "- Reordering skills or sections\n"
        "- Rewriting the summary to emphasize existing evidence\n\n"
        "Set passed=false if there is a fabrication. If unsure, set passed=false and name the claim.\n\n"
        f"DRAFT:\n{draft_json}\n\n"
        f"EVIDENCE (ground truth):\n{evidence_json}"
    )


def verify_draft(draft: ResumeContent, ev: ResumeContent) -> VerifyLog:
    prompt = verify_prompt(draft.model_dump_json(indent=2), ev.model_dump_json(indent=2))
    return _llm().with_structured_output(VerifyLog).invoke(prompt)


def run_workflow(store: Store, max_retries: int = 2) -> str:
    if not store.has("resume_raw") or not store.has("jd_raw"):
        return "Need both resume and job description first."

    print("   |_ extracting requirements from JD...")
    reqs = extract_requirements(store.get("jd_raw"))
    store.put("requirements", reqs)

    print("   |_ extracting evidence from resume...")
    ev = extract_evidence(store.get("resume_raw"))
    store.put("evidence", ev)

    print("   |_ matching requirements to evidence...")
    match = match_requirements(reqs, ev)
    store.put("match_report", match)

    critique = ""
    log = None
    for attempt in range(max_retries + 1):
        print(f"   |_ writing draft (attempt {attempt + 1})...")
        draft = rewrite_resume(ev, match, reqs, critique)
        store.put("draft", draft)

        print("   |_ verifying draft for fabrications...")
        log = verify_draft(draft, ev)
        store.put("verify_log", log)

        if log.passed:
            break
        critique = log.critique
        print(f"   |_ verifier rejected: {critique[:150]}")

    verdict = "clean" if log and log.passed else f"still has issues after {max_retries + 1} attempts"
    return (
        f"Pipeline done. Match score: {match.overall_score}/100. "
        f"Verify: {verdict}. The draft is ready to save."
    )


# --- Tools ---

def make_tools(store: Store, allow_files: bool = False) -> list:
    """Build the tool set bound to one session's Store, so concurrent
    sessions (e.g. Streamlit users) never share state."""

    def load(source: str) -> str:
        source = source.strip()
        if source.startswith(("http://", "https://")) and (source not in store.typed or len(source.split()) != 1):
            return "[ERROR: only links the user typed can be opened. Ask the user to paste the link.]"
        return extract_text(source, allow_files)

    @tool
    def ingest_resume(source: str) -> str:
        """Load the user's resume from a link or pasted text (a file path works only on the command line)."""
        text = load(source)
        if text.startswith("[ERROR"):
            return text
        store.put("resume_raw", text)
        return f"Resume loaded ({len(text)} chars)."

    @tool
    def ingest_job(source: str) -> str:
        """Load the target job posting from a link or pasted text (a file path works only on the command line)."""
        text = load(source)
        if text.startswith("[ERROR"):
            return text
        store.put("jd_raw", text)
        return f"Job posting loaded ({len(text)} chars)."

    @tool
    def run_optimization() -> str:
        """Run the full pipeline: extract requirements, extract evidence, match, rewrite, verify. Needs resume and job loaded."""
        return run_workflow(store)

    @tool
    def ask(query: str) -> str:
        """Answer a question using any loaded artifact (resume, job, requirements, evidence, match report, draft, verify log)."""
        snap = store.snapshot()
        if not snap:
            return "Nothing loaded yet."
        blocks = []
        for name, value in snap.items():
            body = value if isinstance(value, str) else json.dumps(value, indent=2)
            blocks.append(f"=== {name} ===\n{body}")
        prompt = (
            "Answer the user's question using ONLY the context below. If the answer isn't "
            "in the context, say so.\n\n"
            f"QUESTION: {query}\n\n"
            + "\n\n".join(blocks)
        )
        return _as_text(_llm().invoke(prompt).content)

    @tool
    def revise_section(section: str, instruction: str) -> str:
        """Regenerate one section of the draft resume. Valid sections: summary, skills, experience, education, certifications."""
        draft = store.get("draft")
        ev = store.get("evidence")
        if not draft or not ev:
            return "Run optimization first."
        valid = {"summary", "skills", "experience", "education", "certifications"}
        if section not in valid:
            return f"Section must be one of: {', '.join(sorted(valid))}"
        prompt = (
            f"Regenerate ONLY the '{section}' section of this resume based on this "
            f"instruction: {instruction}\n\n"
            "Do NOT invent anything beyond the evidence. Return the full updated resume "
            "with only the target section changed.\n\n"
            f"CURRENT DRAFT:\n{draft.model_dump_json(indent=2)}\n\n"
            f"EVIDENCE (do not exceed):\n{ev.model_dump_json(indent=2)}"
        )
        new_draft = _llm().with_structured_output(ResumeContent).invoke(prompt)
        store.put("draft", new_draft)
        return f"Revised {section}. The new draft is ready to save."

    @tool
    def export_resume(filename: str = "optimized_resume.docx") -> str:
        """Save the current draft resume as a .docx file."""
        draft = store.get("draft")
        if not draft:
            return "No draft yet. Run optimization first."
        render_docx(draft.model_dump(), filename)
        return f"Saved to {filename}."

    tools = [ingest_resume, ingest_job, run_optimization, ask, revise_section]
    return tools + [export_resume] if allow_files else tools


# --- DOCX rendering ---

def _add_heading(doc, text):
    from docx.shared import Pt
    p = doc.add_paragraph()
    run = p.add_run(text.upper())
    run.bold = True
    run.font.size = Pt(12)


def render_docx(data, out_path):
    from docx import Document
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    h = doc.add_paragraph()
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = h.add_run(data.get("name", ""))
    r.bold = True
    r.font.size = Pt(18)
    c = doc.add_paragraph(data.get("contact", ""))
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER

    if data.get("summary"):
        _add_heading(doc, "Professional Summary"); doc.add_paragraph(data["summary"])
    if data.get("skills"):
        _add_heading(doc, "Skills"); doc.add_paragraph(" • ".join(data["skills"]))
    if data.get("experience"):
        _add_heading(doc, "Experience")
        for job in data["experience"]:
            p = doc.add_paragraph()
            p.add_run(f"{job.get('title','')} — {job.get('company','')}").bold = True
            p.add_run(f"   {job.get('dates','')}").italic = True
            for b in job.get("bullets", []):
                doc.add_paragraph(b, style="List Bullet")
    if data.get("education"):
        _add_heading(doc, "Education")
        for ed in data["education"]:
            p = doc.add_paragraph()
            p.add_run(f"{ed.get('degree','')}, {ed.get('school','')}").bold = True
            p.add_run(f"   {ed.get('dates','')}").italic = True
    if data.get("certifications"):
        _add_heading(doc, "Certifications")
        for cert in data["certifications"]:
            doc.add_paragraph(cert, style="List Bullet")
    doc.save(out_path)


# --- Agent ---

SYSTEM = """You are "Resume Coach", a resume-tailoring assistant.

WORKFLOW:
- User shares a resume (file/URL/text): call ingest_resume.
- User shares a job (URL/text): call ingest_job.
- User asks to analyze / optimize / tailor / build: call run_optimization. This runs extract → match → rewrite → verify and stores a draft.
- {save_step}
- Any question about loaded content (resume, job, gaps, what changed, verify results): call ask.
- Tweak one section of the draft: call revise_section.

RULES:
- Never invent or exaggerate the candidate's experience.
- Decline unrelated questions in one sentence.
- Be concise.
"""


def system_prompt(allow_files: bool) -> str:
    step = ("To save the .docx: call export_resume." if allow_files
            else "To save the .docx: tell the user to press the download button in the sidebar.")
    return SYSTEM.replace("{save_step}", step)

def build_agent(store: Store | None = None, allow_files: bool = False):
    store = store or Store()
    llm = ChatGoogleGenerativeAI(model=MODEL, google_api_key=os.getenv("GEMINI_API_KEY"))
    return create_react_agent(llm, make_tools(store, allow_files), prompt=system_prompt(allow_files), checkpointer=MemorySaver())


def no_pictures(text: str) -> str:
    """Turn Markdown pictures into plain links, so showing a reply never loads an address."""
    import re
    return re.sub(r"!+\[", "[", text)


def _as_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
        return "".join(parts).strip()
    return str(content)


def main():
    if not os.getenv("GEMINI_API_KEY"):
        sys.exit("Set GEMINI_API_KEY first (free key at aistudio.google.com/apikey).")

    store = Store()
    agent = build_agent(store, allow_files=True)
    config = {"configurable": {"thread_id": "resume-session"}}

    print("=" * 62)
    print("  Resume Coach — workflow-backed agent.")
    print("  Share a resume, a job link, or paste text anytime.")
    print("  Type 'exit' to quit.")
    print("=" * 62 + "\n")

    while True:
        try:
            user = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!"); break
        if not user:
            continue
        if user.lower() in ("exit", "quit"):
            print("Bye!"); break
        store.typed += user + "\n"

        final = None
        for step in agent.stream(
            {"messages": [HumanMessage(content=user)]}, config, stream_mode="values"
        ):
            msg = step["messages"][-1]
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    args = ", ".join(f"{k}={str(v)[:40]}" for k, v in tc["args"].items())
                    print(f"{tc['name']}({args})")
            elif isinstance(msg, ToolMessage):
                snippet = str(msg.content).splitlines()[0][:80]
                print(f"   |_ {snippet}")
            elif isinstance(msg, AIMessage) and msg.content:
                final = _as_text(msg.content)
        print(f"bot > {final}\n")


if __name__ == "__main__":
    main()