"""Install the optional Windows CPU model and serve it on this machine's loopback interface."""

import atexit
import hashlib
import os
import platform
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile


STORE = Path(__file__).resolve().parents[1] / ".local"
MODEL = "qwen2.5-0.5b-instruct"
WEIGHTS = STORE / f"{MODEL}-q4_k_m.gguf"
ENGINE = STORE / "llama-b13045" / "llama-server.exe"
PACKAGE = "llama-b13045-bin-win-cpu-x64.zip"


def _verified(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def _download(url, path, digest):
    if _verified(path, digest):
        return
    with tempfile.NamedTemporaryFile(dir=STORE, delete=False) as temp:
        partial = Path(temp.name)
    try:
        with urlopen(Request(url, headers={"User-Agent": "ivv-demo"}), timeout=120) as src:
            with partial.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024*1024)
        if not _verified(partial, digest):
            raise RuntimeError(f"Checksum verification failed for {path.name}")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def install():
    if os.name != "nt" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise SystemExit("This bundled CPU installer targets Windows x64. You can connect another model in the app.")
    STORE.mkdir(exist_ok=True)
    archive = STORE / PACKAGE
    _download(f"https://github.com/ggml-org/llama.cpp/releases/download/b13045/{PACKAGE}",
              archive, "02c73a47eb518f9ccb4b1f6bff6e37114da92013d7397df17fc2ab4c9b5145b6")
    _download("https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/" + WEIGHTS.name,
              WEIGHTS, "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db")
    with ZipFile(archive) as package:
        package.extractall(ENGINE.parent)
    print(f"Local model ready in {STORE}")


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def start():
    if not ENGINE.is_file() or not WEIGHTS.is_file():
        raise RuntimeError("Run python -m ivv_graph.local_model to install the local model.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    process = subprocess.Popen(
        [str(ENGINE), "-m", str(WEIGHTS), "--alias", MODEL, "--host", "127.0.0.1",
         "--port", str(port), "-c", "3072", "-t", str(min(4, os.cpu_count() or 2)),
         "--parallel", "1", "--no-webui"],
        cwd=ENGINE.parent, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    atexit.register(stop, process)
    deadline = time.monotonic() + 60
    while process.poll() is None and time.monotonic() < deadline:
        try:
            with urlopen(base + "/health", timeout=1) as response:
                if response.status == 200:
                    return process, base + "/v1"
        except (URLError, TimeoutError):
            time.sleep(.15)
    stop(process)
    raise RuntimeError("The local model did not start. Check the installation or select another provider.")


if __name__ == "__main__":
    install()
