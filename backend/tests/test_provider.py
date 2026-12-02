import asyncio
import httpx
import pytest
from app import rag
from .conftest import account


def test_provider_error_does_not_persist_chat(client, monkeypatch):
    a = account(client, "provideruser")
    chat = client.post("/chats", json={"title": "Provider"}, headers=a).json()["id"]
    monkeypatch.setattr(rag, "add_chunks", lambda *args: None)
    monkeypatch.setattr(rag, "search", lambda question, owner, ids, k, rerank, top_k: [{
        "text": "The answer is 42.", "metadata": {"document_id": ids[0], "filename": "answer.txt",
        "page": 0, "chunk_index": 0}, "distance": 0.1}])
    doc = client.post("/documents", files={"file": ("answer.txt", b"The answer is 42.")}, headers=a)
    assert doc.status_code == 201

    async def failed(messages):
        raise RuntimeError("LLM provider unavailable")

    monkeypatch.setattr(rag, "qwen_answer", failed)
    result = client.post("/rag/query", json={"question": "What is the answer?", "chat_id": chat}, headers=a)
    assert result.status_code == 503
    assert client.get("/chats/" + chat + "/messages", headers=a).json() == []

    received = []
    async def working(messages):
        received.append(messages)
        return "It is 42 [1]."

    monkeypatch.setattr(rag, "qwen_answer", working)
    result = client.post("/rag/query", json={"question": "What is the answer?", "chat_id": chat}, headers=a)
    assert result.status_code == 200
    assert result.json()["sources"][0]["document_id"] == doc.json()["id"]
    assert len([message for message in received[0] if "What is the answer?" in message["content"]]) == 1
    assert [m["role"] for m in client.get("/chats/" + chat + "/messages", headers=a).json()] == ["user", "assistant"]


def test_qwen_bounded_retries(monkeypatch):
    original_client = httpx.AsyncClient
    attempts = []

    def handler(request):
        attempts.append(request)
        if len(attempts) < 3:
            return httpx.Response(429)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Answer [1]"}}]})

    monkeypatch.setattr(rag.httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(handler), **kwargs))
    monkeypatch.setenv("QWEN_API_KEY", "test-only")

    async def no_wait(seconds):
        pass

    monkeypatch.setattr(rag.asyncio, "sleep", no_wait)
    answer = asyncio.run(rag.qwen_answer([{"role": "user", "content": "Question"}]))
    assert answer == "Answer [1]"
    assert len(attempts) == 3


def test_qwen_timeout_is_bounded(monkeypatch):
    original_client = httpx.AsyncClient
    attempts = []

    def handler(request):
        attempts.append(request)
        raise httpx.ConnectTimeout("timeout")

    monkeypatch.setattr(rag.httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(handler), **kwargs))
    monkeypatch.setenv("QWEN_API_KEY", "test-only")

    async def no_wait(seconds):
        pass

    monkeypatch.setattr(rag.asyncio, "sleep", no_wait)
    with pytest.raises(RuntimeError, match="unavailable"):
        asyncio.run(rag.qwen_answer([{"role": "user", "content": "Question"}]))
    assert len(attempts) == 3


def test_stream_retries_before_first_token(monkeypatch):
    original_client = httpx.AsyncClient
    attempts = []

    def handler(request):
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(429)
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"Hello"}}]}\n\ndata: [DONE]\n')

    monkeypatch.setattr(rag.httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(handler), **kwargs))
    monkeypatch.setenv("QWEN_API_KEY", "test-only")

    async def no_wait(seconds):
        pass

    async def collect():
        return [token async for token in rag.qwen_stream([{"role": "user", "content": "Question"}])]

    monkeypatch.setattr(rag.asyncio, "sleep", no_wait)
    assert asyncio.run(collect()) == ["Hello"]
    assert len(attempts) == 2


@pytest.mark.parametrize("body", [
    'data: {"choices":[{"delta":{"content":"Partial"}}]}\n\n',
    'data: {"choices":[{"delta":{"content":"Partial"},"finish_reason":"length"}]}\n\ndata: [DONE]\n',
    'data: invalid-json\n\ndata: [DONE]\n',
    'data: {"choices":[{"delta":{"content":42}}]}\n\ndata: [DONE]\n',
    'data: [DONE]\n',
    'data: {"choices":[{"delta":{"content":"   "}}]}\n\ndata: [DONE]\n',
])
def test_incomplete_or_invalid_stream_is_rejected(monkeypatch, body):
    original_client = httpx.AsyncClient
    monkeypatch.setattr(rag.httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, text=body)), **kwargs))
    monkeypatch.setenv("QWEN_API_KEY", "test-only")

    async def collect():
        return [token async for token in rag.qwen_stream([])]

    with pytest.raises(RuntimeError):
        asyncio.run(collect())


@pytest.mark.parametrize("choice", [
    {"message": {"content": None}},
    {"message": {"content": "   "}},
    {"message": {"content": "Partial"}, "finish_reason": "length"},
    {"message": {"content": ["not", "text"]}},
])
def test_incomplete_or_empty_answer_is_rejected(monkeypatch, choice):
    original_client = httpx.AsyncClient
    monkeypatch.setattr(rag.httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": [choice]})), **kwargs))
    monkeypatch.setenv("QWEN_API_KEY", "test-only")
    with pytest.raises(RuntimeError):
        asyncio.run(rag.qwen_answer([]))


def test_truncated_provider_stream_does_not_save_partial_exchange(client, monkeypatch):
    headers = account(client, "truncatedstream")
    chat = client.post("/chats", json={"title": "Truncated"}, headers=headers).json()["id"]
    monkeypatch.setattr(rag, "add_chunks", lambda *args: None)
    doc = client.post("/documents", headers=headers, files={"file": ("answer.txt", b"Answer is 42")}).json()
    monkeypatch.setattr(rag, "search", lambda *args: [{"text": "Answer is 42", "metadata": {
        "document_id": doc["id"], "filename": "answer.txt", "page": 0, "chunk_index": 0}}])
    original_client = httpx.AsyncClient
    monkeypatch.setattr(rag.httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200,
            text='data: {"choices":[{"delta":{"content":"Partial answer"}}]}\n\n')), **kwargs))
    monkeypatch.setenv("QWEN_API_KEY", "test-only")
    response = client.post("/rag/query/stream", headers=headers,
                           json={"question": "What?", "chat_id": chat})
    assert "Partial answer" in response.text
    assert "event: error" in response.text and "event: done" not in response.text
    assert client.get("/chats/" + chat + "/messages", headers=headers).json() == []


def test_source_search_needs_no_llm_key_and_does_not_write_chat(client, monkeypatch):
    headers = account(client, "searchonly")
    chat = client.post("/chats", json={"title": "Read only"}, headers=headers).json()["id"]
    monkeypatch.setattr(rag, "add_chunks", lambda *args: None)
    doc = client.post("/documents", headers=headers, files={"file": ("answer.txt", b"Answer is 42")}).json()
    calls = []

    def search(question, owner, ids, k, rerank, top_k):
        calls.append((question, ids, k, rerank, top_k))
        return [{"text": "Answer is 42", "metadata": {
            "document_id": doc["id"], "filename": "answer.txt", "page": 0, "chunk_index": 0}}]

    monkeypatch.setattr(rag, "search", search)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    response = client.post("/rag/search", headers=headers, json={
        "question": "  What?  ", "chat_id": chat, "document_ids": [doc["id"]],
        "k": 7, "top_k": 2, "rerank": False})
    assert response.status_code == 200
    assert response.json()["sources"][0]["citation"] == 1
    assert calls == [("What?", [doc["id"]], 7, False, 2)]
    assert client.get("/chats/" + chat + "/messages", headers=headers).json() == []


@pytest.mark.parametrize("endpoint", ["/rag/query", "/rag/query/stream"])
def test_extractive_chat_uses_real_excerpts_without_llm(client, monkeypatch, endpoint):
    headers = account(client, "extractiveuser")
    chat = client.post("/chats", json={"title": "Excerpts"}, headers=headers).json()["id"]
    monkeypatch.setattr(rag, "add_chunks", lambda *args: None)
    doc = client.post("/documents", headers=headers, files={"file": ("notes.txt", b"The warranty is 24 months.")}).json()
    monkeypatch.setattr(rag, "search", lambda *args: [{"text": "The warranty is 24 months.", "metadata": {
        "document_id": doc["id"], "filename": "notes.txt", "page": 0, "chunk_index": 0}}])
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    response = client.post(endpoint, headers=headers, json={
        "question": "Warranty?", "chat_id": chat, "answer_mode": "extractive", "rerank": False})
    assert response.status_code == 200
    if endpoint.endswith("stream"):
        assert "event: done" in response.text and "event: error" not in response.text
    else:
        assert response.json()["sources"][0]["citation"] == 1
    history = client.get("/chats/" + chat + "/messages", headers=headers).json()
    assert [message["role"] for message in history] == ["user", "assistant"]
    assert "not an LLM-generated answer" in history[-1]["content"]
    assert "[1] notes.txt\nThe warranty is 24 months." in history[-1]["content"]
