"""Start a localhost-only SQLite workspace using already installed dependencies."""
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    runtime = root / "runtime" / "local"
    runtime.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        DATABASE_URL="sqlite:///" + (runtime / "rag.sqlite3").as_posix(),
        DATA_DIR=str(runtime),
        JWT_SECRET=secrets.token_urlsafe(48),
        API_URL="http://127.0.0.1:8010",
    )
    sys.path.insert(0, str(root / "backend"))
    from app import models  # noqa: F401
    from app.core import Base, engine

    Base.metadata.create_all(engine)  # Local convenience; Compose uses Alembic.
    engine.dispose()
    processes = []
    try:
        processes.append(subprocess.Popen([
            sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8010"],
            cwd=root / "backend"))
        for _ in range(40):
            if processes[0].poll() is not None:
                raise RuntimeError("Backend stopped during startup; check its output.")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8010/health/live", timeout=1):
                    break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(0.5)
        else:
            raise RuntimeError("Backend did not become ready.")
        processes.append(subprocess.Popen([
            sys.executable, "-m", "streamlit", "run", str(root / "frontend" / "app.py"),
            "--server.address=127.0.0.1", "--server.port=8502", "--server.headless=true",
            "--browser.gatherUsageStats=false"], cwd=root))
        print("Open http://127.0.0.1:8502. Create an account, upload a document, then use Search sources.", flush=True)
        print("Ctrl+C stops both servers. Restarting invalidates tokens; documents and accounts remain local.", flush=True)
        while all(process.poll() is None for process in processes):
            time.sleep(0.5)
        raise RuntimeError("A local server stopped; check its output.")
    except KeyboardInterrupt:
        pass
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


if __name__ == "__main__":
    main()
