# Talent Market Scout Agent
LangGraph StateGraph agent: hiring request → clarify (interrupt) → plan
→ approve plan (interrupt) → fetch Adzuna postings → analyse
→ structured market brief (Pydantic → JSON + Markdown).

## Rules
- Python 3.11+, LangGraph + LangChain. Typed state (TypedDict + Pydantic models).
- All numbers in the brief (counts, medians, percentiles, skill counts) are computed in
  Python from postings. The LLM extracts and writes; it never invents numbers.
- Secrets only in .env (never commit). Keep .env.example up to date.
- Every new function gets a pytest test. Tests must not call real APIs: mock the LLM
  and use saved Adzuna JSON fixtures in tests/fixtures/.
- Small, readable functions. Comment every "why", not every "what".
- After changing code, run `pytest -q` and fix failures before saying you're done.
- Never add the assessment PDF to the repo.
