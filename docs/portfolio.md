# Multi-Document RAG — portfolio walkthrough

## Public demonstration

Open https://55aiai.github.io/rag-multi-doc-assistant/ and choose the return-policy
example question. Follow the numbered source, disable the relevant document and
repeat the question to see the empty result. Upload a small UTF-8 TXT/CSV/MD file,
ask about a distinctive word in it and inspect the retrieved passage.

This browser demonstration uses real BM25 lexical ranking and exact excerpts.
It does not run MiniLM, Qwen, account authentication or the Python server. These
boundaries are displayed in the interface. No visitor document is transmitted or
stored outside the tab; reload restores only the synthetic examples.

## Full application

The repository includes a separate Streamlit/FastAPI application with account
registration, owner-scoped documents/chats, PDF/DOCX/TXT/CSV extraction, MiniLM
embeddings, Chroma filters, optional CrossEncoder reranking and Qwen streaming.
Exact-excerpt chat can be used without a Qwen key. The SQLite launcher provides a
local workspace; Docker Compose runs PostgreSQL and persistent volumes.

## Engineering decisions worth discussing

- SQL ownership checks precede access; Chroma repeats the owner/document filter.
- Upload validation bounds bytes, extracted text, page count and DOCX expansion.
- Document processing/deletion states exclude incomplete records from retrieval.
- The source review UI uses the same scope and retrieval settings as chat.
- Citation numbers refer to final retrieval order; full source chunks are inspectable.
- Missing completion, malformed tokens and truncated generation do not save partial
  exchanges. A lost final connection is shown as unconfirmed rather than successful.
- The public demo has no provider credentials or shared visitor data.

## Resume description

Built a multi-document assistant with FastAPI, SQLAlchemy/PostgreSQL, Streamlit and
Chroma. Implemented authenticated document/chat isolation, embedding retrieval,
optional reranking, source previews, streaming Qwen integration and failure handling.
Added a public interactive evidence demo and automated API, UI and deployment checks.

Live Qwen quality has not been benchmarked by this release. The small synthetic
retrieval dataset is a smoke example, not evidence of general accuracy.
