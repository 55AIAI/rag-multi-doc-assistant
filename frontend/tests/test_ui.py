"""Exercise actual Streamlit widgets against controlled API responses."""
import json
from pathlib import Path
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_source_search_controls_and_stale_results():
    calls = []
    source = {"citation": 1, "document_id": "doc-a", "filename": "manual.txt", "page": None,
              "chunk_index": 0, "preview": "A complete source excerpt.", "distance": 0.1234}

    def handler(request):
        calls.append((request.method, request.url.path, json.loads(request.content) if request.content else None))
        return httpx.Response(200, json={
            "/auth/me": {"username": "ui-check"},
            "/documents": [{"id": "doc-a", "filename": "manual.txt", "status": "ready", "file_size": 26, "chunk_count": 1}],
            "/chats": [], "/rag/search": {"sources": [source], "retrieval_ms": 2.5},
        }[request.url.path])

    original = httpx.Client
    with patch("httpx.Client", lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs)):
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state.token = "test-only"
        app.run()
        assert not app.exception
        next(control for control in app.text_input if control.label == "Search question").set_value("Manual?")
        next(control for control in app.checkbox if control.label == "Rerank passages").uncheck()
        next(button for button in app.button if button.label == "Find sources").click().run()
        assert not app.exception
        requests = [call for call in calls if call[1] == "/rag/search"]
        assert requests == [("POST", "/rag/search", {"question": "Manual?", "document_ids": None,
                                                   "k": 10, "top_k": 3, "rerank": False})]
        assert any("[1] manual.txt" in item.value for item in app.text)
        assert any("A complete source excerpt." in item.value for item in app.text)
        assert not any(path.startswith("/rag/query") for _, path, _ in calls)
        next(control for control in app.number_input if control.label == "Sources to show").set_value(2).run()
        assert any("Search again" in item.value for item in app.info)


def test_temporary_outage_keeps_session_but_expired_token_clears_it():
    status = [503]

    def handler(request):
        return httpx.Response(status[0], json={"detail": "Unavailable"})

    original = httpx.Client
    with patch("httpx.Client", lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs)):
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state.token = "test-only"
        app.run()
        assert not app.exception and app.session_state.token == "test-only"
        assert any(button.label == "Retry connection" for button in app.button)
        status[0] = 401
        app.run()
        assert not app.exception and "token" not in app.session_state
        assert [tab.label for tab in app.tabs] == ["Sign in", "Create account"]
