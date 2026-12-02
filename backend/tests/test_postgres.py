"""Run with TEST_POSTGRES_URL pointing to a disposable rag_test database."""
import os
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from app.core import Base, password_hash
from app.models import Chat, Document, Message, User


@pytest.mark.integration
def test_postgres_models_and_cascade():
    url = os.getenv("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("TEST_POSTGRES_URL is not set")
    if make_url(url).database != "rag_test":
        pytest.fail("Integration tests require the disposable rag_test database")
    engine = create_engine(url)
    try:
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            user = User(username="integration_user", email="integration@example.test", password_hash=password_hash("long-test-password"))
            db.add(user)
            db.flush()
            doc = Document(owner_id=user.id, original_filename="test.txt", content_type="text/plain",
                           file_size=4, storage_path="/tmp/test.txt", status="ready")
            chat = Chat(owner_id=user.id, title="Integration")
            db.add_all([doc, chat])
            db.flush()
            db.add(Message(chat_id=chat.id, role="user", content="Hello"))
            db.commit()
            assert db.scalar(select(Document).where(Document.owner_id == user.id)).id == doc.id
            assert len(chat.messages) == 1
            db.delete(chat)
            db.commit()
            assert db.scalars(select(Message).where(Message.chat_id == chat.id)).all() == []
    finally:
        Base.metadata.drop_all(engine)
        engine.dispose()


@pytest.mark.integration
def test_postgres_private_api_and_extractive_stream(monkeypatch, tmp_path):
    url = os.getenv("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("TEST_POSTGRES_URL is not set")
    if make_url(url).database != "rag_test":
        pytest.fail("Integration tests require the disposable rag_test database")
    from fastapi.testclient import TestClient
    from sqlalchemy.orm import sessionmaker
    from app import main, rag
    from app.core import db_session
    from .conftest import account
    from .test_rag import FakeEmbeddings
    import chromadb

    engine = create_engine(url)
    Base.metadata.create_all(engine)
    maker = sessionmaker(engine, expire_on_commit=False)

    def database():
        with maker() as session:
            yield session

    collection = chromadb.PersistentClient(path=str(tmp_path / "vectors")).get_or_create_collection("private_documents")
    monkeypatch.setattr(rag, "embedding_model", lambda: FakeEmbeddings())
    monkeypatch.setattr(rag, "collection", lambda: collection)
    monkeypatch.setattr(main, "SessionLocal", maker)
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    main.app.dependency_overrides[db_session] = database
    try:
        with TestClient(main.app) as client:
            owner, other = account(client, "pg_owner"), account(client, "pg_other")
            doc = client.post("/documents", headers=owner, files={"file": ("manual.txt", b"alpha warranty 24 months")})
            assert doc.status_code == 201, doc.text
            did = doc.json()["id"]
            chat = client.post("/chats", headers=owner, json={"title": "Warranty"}).json()["id"]
            response = client.post("/rag/query/stream", headers=owner, json={
                "question": "alpha warranty", "chat_id": chat, "rerank": False, "answer_mode": "extractive"})
            assert "event: done" in response.text and "event: error" not in response.text
            assert len(client.get("/chats/" + chat + "/messages", headers=owner).json()) == 2
            assert client.get("/documents", headers=other).json() == []
            assert client.post("/rag/search", headers=other, json={"question": "alpha", "document_ids": [did]}).status_code == 404
            assert client.delete("/documents/" + did, headers=owner).status_code == 204
            assert client.post("/rag/search", headers=owner, json={"question": "alpha"}).json()["sources"] == []
    finally:
        main.app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()
