# Portfolio release 1.1

Prepared on 2026-12-02.

## Release contents

Evidence review, numbered full source chunks, retrieval settings, stable incomplete
stream behavior, stateless source search and exact-excerpt chat without a paid model.
The full API preserves Qwen as a separately selected generation mode. Old chat source
records remain readable and no relational schema change is required.

The public Pages demo is browser-local BM25 with exact excerpts. It provides document
selection, TXT/CSV/MD upload, chunking, real scores, source inspection, empty-result
handling, deletion/reset and responsive panes. It uses synthetic defaults and never
claims to run the server's embedding model or an LLM.

## Verification

Local checks before publication: 38 Python API/UI/format tests passed, 2 PostgreSQL tests
reserved for the clean CI database; 4 browser-retrieval tests passed. Chrome exercised
upload, filtering, exact source references, no-match handling, literal HTML, preview,
deletion and mobile layout at 390 × 844 without JavaScript errors.

The release workflow installs dependencies in clean Python 3.12 environments, checks
package consistency, runs the full test suites, validates SQLite/PostgreSQL migrations,
exercises API ownership and extractive streaming on PostgreSQL, builds both Docker
images, and runs browser checks. The Pages workflow waits for its success.

Transformer 4.57.3 and Hub 0.36.2 are explicitly constrained together, resolving the
incompatibility found in the shared development environment. Pinned application
dependencies were installed into the project environment for local verification.

## Operational scope

This is a portfolio/demo release. The public deployment contains no shared server
accounts or provider secrets. Hosting the full Python application publicly still
requires the deployment controls in security.md. Live Qwen inference was not invoked
without an explicitly configured API key, and no generation accuracy is claimed.

Legacy uploaded PDF/chat data is untracked at the current release tip but earlier
commits were not rewritten. Local runtime data and credentials are not in the demo.
