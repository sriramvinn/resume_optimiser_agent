# Resume coach

An agent that rewrites a CV for one job, then checks its own draft for made-up claims.

## How it works

1. It reads the CV and the job advert, and turns both into structured data.
2. It matches each requirement to evidence in the CV: covered, partial or missing.
3. It rewrites the CV, with instructions to use only that evidence.
4. A separate Gemini call compares the draft with the facts taken from the original CV. It looks for invented facts, such as employers, job titles, dates, degrees and numbers.
5. If it finds any, the draft is rewritten with the checker's notes, up to twice.

You can then ask questions, change one section, and download the result as a Word file.

Built with LangGraph, Gemini, Pydantic and Streamlit.

## Run it

You need Python 3.10 or newer and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/sriramvinn/resume_optimiser_agent.git
cd resume_optimiser_agent
pip install -r requirements.txt
export GEMINI_API_KEY="your key"
streamlit run app.py
```

To run the tests: `pip install pytest && pytest`. They don't need a real key.

## Safety

- The chat can't read or save files on the server. An uploaded CV is kept in a temporary file while it is read, then deleted.
- It opens only links that appear in what you type or paste, and only public addresses. Every connection is checked, including redirects.

## Known limits

- The checker is a language model, so it can miss things or flag a claim that is fine. Read the draft before you send it.
- A draft that still fails after the last try can be downloaded.
- Changing one section later doesn't run the check again.
- Some job sites block automatic reading. Paste the advert's text instead.
