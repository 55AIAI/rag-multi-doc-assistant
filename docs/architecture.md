# Architecture

The backend is a modular monolith. FastAPI handles authentication and access checks, SQLAlchemy stores users/documents/chats/messages, a local Chroma collection stores vectors, and a file volume stores originals. Streamlit calls the API with a bearer token, never the database or vector index. Alembic creates the SQL schema.

The upload request validates the bounded file, extracts pages or text, splits chunks, commits a processing record, upserts vectors with deterministic IDs and marks the record ready. Failed indexing marks the record failed and attempts vector cleanup. Search includes ready document IDs owned by the token subject, then repeats the owner filter inside Chroma. Delete first marks deleting, removes vectors and file, then removes metadata; a failed delete can be retried.

Qwen receives only retrieved context plus the question. Both normal and SSE query routes share retrieval and ownership checks. A chat exchange is saved once after the complete answer. No LLM call occurs for empty retrieval. Client disconnects during SSE do not persist partial answers.

## Evidence review and completion contracts

The source review UI uses `/rag/search`, which never invokes Qwen and does not write
messages. Its selected document IDs and retrieval settings are identical to those sent
with chat questions. Stored search results are marked stale when those settings or the
set of ready documents change.

New sources have a `citation` number corresponding to their final retrieval order;
the prompt uses that same order. `preview` now contains the whole retrieved chunk, up
to the configured chunk size, so users can inspect the text supplied to the model.
Old chat source records without citation numbers remain readable. These are references
to retrieved passages, not a semantic verification of the generated answer.

Provider streams must deliver nonblank text and the `[DONE]` terminator. A malformed
chunk, missing terminator or non-stop finish reason fails the exchange; partial tokens
can be shown as incomplete but are not committed to chat history. The API emits `done`
only after persisting a complete exchange. If the connection drops after persistence
but before `done` arrives, the UI asks users to check history before retrying.
