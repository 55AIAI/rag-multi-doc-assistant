"""Serve the browser demo with consistent JavaScript MIME types on Windows/Linux."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar


class Handler(SimpleHTTPRequestHandler):
    extensions_map: ClassVar[dict[str, str]] = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".js": "text/javascript"}


if __name__ == "__main__":
    directory = Path(__file__).resolve().parents[1] / "demo"
    with ThreadingHTTPServer(("127.0.0.1", 5090), partial(Handler, directory=str(directory))) as server:
        print("Demo: http://127.0.0.1:5090", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
