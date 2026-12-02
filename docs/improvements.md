# Evidence review — first improvement stage

Verified locally on 2026-12-02.

## Implemented

- A Search sources tab using the authenticated retrieval-only API, with document
  scope, candidate/source limits and optional reranking shared with chat queries.
- Numbered sources aligned with prompt references, complete retrieved chunks and
  raw retrieval scores. Old source records without numbers remain readable.
- Stale-result detection after document or retrieval-setting changes.
- Rejection of empty, malformed and truncated LLM output. Incomplete streams do not
  write partial exchanges to chat history; the UI requires completion confirmation.
- Whitespace-only question validation and UI session preservation during outages.
- A local SQLite/API/Streamlit launcher at `python scripts/run_local.py` when run
  with the project environment's Python. Account data stays under ignored `runtime/`.

## Verification

- Backend suite: 31 tests passed, 1 PostgreSQL integration test skipped.
- Changed Python modules compiled successfully; Ruff and Git whitespace checks passed.
- Streamlit AppTest with controlled API responses verified settings, numbered excerpts,
  stale-result notices and absence of generation requests in source-search mode.
- Chrome used a real local API, MiniLM embeddings and Chroma: registration, sign-in,
  two synthetic TXT uploads, ranked source search and mobile layout at 390 × 844.
  No JavaScript exceptions were observed. Reranking was disabled in this browser run;
  its ordering remains covered by the backend tests.

The shared Python installation had Transformers 4.57.3 with an incompatible
Hugging Face Hub 1.32.0. Local verification used a project `.venv` reusing installed
packages and overriding Hub to 0.36.2 there. No shared installation was changed.
This run did not validate a fresh installation of all pinned dependencies.

Live Qwen inference, PostgreSQL deployment and a representative retrieval benchmark
remain outside this stage. Provider behavior is covered with controlled transport
responses; no model-quality or accuracy percentage is claimed.

![Source review on synthetic documents](screenshots/source-search.png)
