"""Launch both local services from the current checkout on Windows."""
from pathlib import Path
import json
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / ".venv" / "logs"
LOGS.mkdir(parents=True, exist_ok=True)


def launch(name, port, args, path, check):
    url = f"http://127.0.0.1:{port}"
    log_path = LOGS / f"{name}.log"
    process = None
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)):
            with log_path.open("wb") as log:
                process = subprocess.Popen(
                    [sys.executable, "-m", *args, "--port", str(port)]
                    if name == "api" else [sys.executable, "-m", *args, "--server.port", str(port)],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
    for _ in range(180):
        try:
            with urllib.request.urlopen(url + path, timeout=2) as response:
                if check(response.read()):
                    print(name, "ready", url, flush=True)
                    return url
        except (OSError, ValueError):
            pass
        if process and process.poll() is not None:
            break
        time.sleep(0.5)
    raise RuntimeError(f"Check port {port} and {log_path}")


if __name__ == "__main__":
    dashboard = launch("dashboard", 8501, [
        "streamlit", "run", "app/main.py", "--server.address=127.0.0.1",
        "--server.headless=true", "--browser.gatherUsageStats=false",
    ], "/_stcore/health", lambda data: data.strip() == b"ok")
    launch("api", 8000, ["uvicorn", "app.api.routes:app", "--host", "127.0.0.1"],
           "/api/health", lambda data: json.loads(data).get("app") == "MedSight AI")
    webbrowser.open(dashboard)
