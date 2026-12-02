"""Streamlit client. All private data is fetched through the authenticated API."""
import json
import os

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Private RAG Assistant", page_icon="📚", layout="wide")


class AuthenticationExpired(ValueError):
    pass


def request(method, path, **kwargs):
    headers = {"Authorization": "Bearer " + st.session_state.token} if st.session_state.get("token") else {}
    try:
        with httpx.Client(timeout=180) as client:
            response = client.request(method, API + path, headers=headers, **kwargs)
        if response.status_code == 401 and st.session_state.get("token"):
            raise AuthenticationExpired("Your session expired. Sign in again.")
        if response.status_code >= 400:
            raise ValueError(str(response.json().get("detail", "Request failed")))
        return response.json() if response.content else None
    except httpx.RequestError as exc:
        raise ValueError("Backend is unavailable") from exc


def show_sources(references):
    for index, source in enumerate(references, 1):
        with st.container(border=True):
            citation = source.get("citation") or index
            page = str(source["page"]) if source.get("page") else "n/a"
            st.text(f"[{citation}] {source['filename']} · page {page} · chunk {source['chunk_index']}")
            st.text(source["preview"])
            scores = []
            if source.get("distance") is not None:
                scores.append(f"Vector distance: {source['distance']:.4f} (smaller is closer)")
            if source.get("rerank_score") is not None:
                scores.append(f"Reranker score: {source['rerank_score']:.4f}")
            if scores:
                st.caption(" · ".join(scores) + " · Retrieval scores are not confidence percentages.")


if not st.session_state.get("token"):
    st.title("📚 Private RAG Assistant")
    login_tab, register_tab = st.tabs(["Sign in", "Create account"])
    with login_tab, st.form("login"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            try:
                st.session_state.token = request("POST", "/auth/login", json={"email": email, "password": password})["access_token"]
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    with register_tab, st.form("register"):
        username = st.text_input("Username")
        email_new = st.text_input("Email", key="register_email")
        password_new = st.text_input("Password (at least 12 characters)", type="password", key="register_password")
        if st.form_submit_button("Create account"):
            try:
                request("POST", "/auth/register", json={"username": username, "email": email_new, "password": password_new})
                st.success("Account created. Sign in to continue.")
            except ValueError as exc:
                st.error(str(exc))
    st.stop()

try:
    profile = request("GET", "/auth/me")
except AuthenticationExpired:
    st.session_state.clear()
    st.rerun()
except ValueError as exc:
    st.error(str(exc))
    st.button("Retry connection")
    st.stop()

with st.sidebar:
    st.title("📚 Documents")
    st.caption("Signed in as " + profile["username"])
    if st.button("Sign out"):
        st.session_state.clear()
        st.rerun()
    st.divider()
    upload = st.file_uploader("Upload PDF, DOCX, TXT or CSV", type=["pdf", "docx", "txt", "csv"])
    if upload and st.button("Process document", type="primary"):
        try:
            result = request("POST", "/documents", files={"file": (upload.name, upload.getvalue(), upload.type)})
            st.success(f"Indexed {result['chunk_count']} chunks")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    try:
        documents = request("GET", "/documents")
        ready = [doc for doc in documents if doc["status"] == "ready"]
        selected = st.multiselect("Search in", [doc["id"] for doc in ready],
            format_func=lambda did: next(doc["filename"] + " (" + did[:8] + ")" for doc in ready if doc["id"] == did))
        st.caption("No selection searches all ready documents in your account.")
    except ValueError as exc:
        st.error(str(exc))
        documents, ready, selected = [], [], []
    with st.expander("Retrieval settings"):
        k = st.number_input("Candidate passages", min_value=1, max_value=30, value=10)
        top_k = st.number_input("Sources to show", min_value=1, max_value=min(10, k), value=min(3, k))
        use_reranker = st.checkbox("Rerank passages", value=True)
        st.caption("Reranking may download a model on the first search.")
    st.divider()
    st.subheader("Chats")
    with st.form("new_chat"):
        title = st.text_input("New chat title")
        if st.form_submit_button("Create chat"):
            try:
                st.session_state.chat_id = request("POST", "/chats", json={"title": title})["id"]
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    try:
        chats = request("GET", "/chats")
        ids = [chat["id"] for chat in chats]
        if ids:
            if st.session_state.get("chat_id") not in ids:
                st.session_state.chat_id = ids[0]
            st.session_state.chat_id = st.selectbox("Chat", ids, index=ids.index(st.session_state.chat_id),
                format_func=lambda cid: next(chat["title"] for chat in chats if chat["id"] == cid))
            if st.button("Delete chat"):
                request("DELETE", "/chats/" + st.session_state.chat_id)
                st.session_state.pop("chat_id", None)
                st.rerun()
    except ValueError as exc:
        st.error(str(exc))

st.title("Document assistant")
chat_tab, search_tab, library_tab = st.tabs(["Chat", "Search sources", "Document library"])
settings = {"document_ids": selected or None, "k": k, "top_k": top_k, "rerank": use_reranker}
scope = sorted(selected or [doc["id"] for doc in ready])
with search_tab:
    st.subheader("Find evidence in your documents")
    st.caption("Retrieve excerpts without calling the LLM. No Qwen API key is required.")
    with st.form("source_search"):
        search_question = st.text_input("Search question", max_chars=8000)
        submitted = st.form_submit_button("Find sources", type="primary", disabled=not ready)
    if not ready:
        st.info("Upload and process a document to search its contents.")
    if submitted:
        if not search_question.strip():
            st.warning("Enter a question to search for.")
        else:
            try:
                with st.spinner("Searching your documents…"):
                    result = request("POST", "/rag/search", json={"question": search_question, **settings})
                st.session_state.source_search_result = {
                    "question": search_question, "settings": settings, "scope": scope, "result": result}
            except ValueError as exc:
                st.session_state.pop("source_search_result", None)
                st.error(str(exc))
    saved = st.session_state.get("source_search_result")
    if saved and saved["settings"] == settings and saved["scope"] == scope:
        result = saved["result"]
        st.text("Question: " + saved["question"])
        st.caption(f"{len(result['sources'])} excerpts · server retrieval {result['retrieval_ms']:.2f} ms")
        if result["sources"]:
            show_sources(result["sources"])
        else:
            st.info("No excerpts found in the selected documents.")
    elif saved:
        st.info("Documents or retrieval settings changed. Search again to refresh the excerpts.")
with library_tab:
    if not documents:
        st.info("Upload a document to start.")
    for document in documents:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            left.text(document["filename"])
            left.caption(f"{document['status']} · {document['file_size']} bytes · {document['chunk_count']} chunks")
            if right.button("Delete", key="delete_" + document["id"]):
                try:
                    request("DELETE", "/documents/" + document["id"])
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
with chat_tab:
    answer_mode = st.radio("Answer mode", ["extractive", "qwen"], horizontal=True,
        format_func=lambda value: "Exact excerpts (no LLM)" if value == "extractive" else "Qwen (API key required)")
    st.caption("Exact excerpts quote retrieved text. Qwen generates an answer from the same sources.")
    chat_id = st.session_state.get("chat_id")
    if not chat_id:
        st.info("Create a chat in the sidebar.")
    else:
        try:
            history = request("GET", "/chats/" + chat_id + "/messages")
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        for message in history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["sources"]:
                    with st.expander("Sources"):
                        show_sources(message["sources"])
        if question := st.chat_input("Ask about your documents"):
            with st.chat_message("user"):
                st.markdown(question)
            payload = {"question": question, "chat_id": chat_id, "answer_mode": answer_mode, **settings}
            with st.chat_message("assistant"):
                answer_box = st.empty()
                answer = ""
                references = []
                error = None
                completed = False
                try:
                    with httpx.Client(timeout=180) as client, client.stream(
                            "POST", API + "/rag/query/stream", json=payload,
                            headers={"Authorization": "Bearer " + st.session_state.token}) as response:
                        response.raise_for_status()
                        kind = ""
                        for line in response.iter_lines():
                            if line.startswith("event: "):
                                kind = line[7:]
                            elif line.startswith("data: "):
                                data = json.loads(line[6:])
                                if kind == "sources":
                                    references = data
                                elif kind == "token":
                                    answer += data
                                    answer_box.markdown(answer + "▌")
                                elif kind == "error":
                                    error = data
                                elif kind == "done":
                                    completed = True
                    answer_box.markdown(answer)
                    if error:
                        st.error(error)
                    elif not completed:
                        st.error("Connection ended before completion was confirmed. Reload the chat before retrying.")
                    elif references:
                        with st.expander("Sources"):
                            show_sources(references)
                except (httpx.HTTPError, ValueError) as exc:
                    st.error(str(exc))
