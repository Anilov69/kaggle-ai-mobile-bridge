#!/usr/bin/env python3
"""Kaggle AI Mobile Bridge - one-cell starter.

Usage, in a Kaggle notebook cell (GPU on, internet on):

    !git clone https://github.com/Anilov69/kaggle-ai-mobile-bridge /kaggle/working/kaggle-ai-mobile-bridge 2>/dev/null; python /kaggle/working/kaggle-ai-mobile-bridge/bridge/start.py

It installs what is missing, downloads an abliterated GGUF model,
starts the FastAPI server and opens a public tunnel, then prints one
link to open on your phone.
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = int(os.environ.get("PORT", "8000"))

ON_KAGGLE = os.path.isdir("/kaggle/working")
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/kaggle/working/models" if ON_KAGGLE else HERE.parent / "models"))
BIN_DIR = Path(os.environ.get("BIN_DIR", "/kaggle/working/bin" if ON_KAGGLE else HERE.parent / "bin"))

# Tried in order until one has a GGUF file.
CANDIDATE_REPOS = [
    "mradermacher/Qwen3-8B-abliterated-GGUF",
    "bartowski/Qwen3-8B-abliterated-GGUF",
    "mradermacher/Qwen3-8B-Instruct-abliterated-GGUF",
    "QuantFactory/Qwen3-8B-abliterated-GGUF",
]

OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_MODEL = "bridge"


# --------------------------------------------------------------------------
# setup
# --------------------------------------------------------------------------
def pip_install(*args: str) -> int:
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *args]
    return subprocess.run(cmd).returncode


def ensure_deps() -> None:
    for mod, pkg in (("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("huggingface_hub", "huggingface_hub")):
        try:
            __import__(mod)
        except Exception:
            print(f"[setup] installing {pkg} ...", flush=True)
            pip_install(pkg)


def ensure_ollama() -> None:
    if shutil.which("ollama"):
        return
    print("[setup] installing Ollama ...", flush=True)
    if not shutil.which("zstd"):
        print("[setup] installing zstd ...", flush=True)
        subprocess.run("apt-get update -qq && apt-get install -y -qq zstd", shell=True, check=False)
    subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=False)
    if not shutil.which("ollama"):
        raise RuntimeError("Ollama install failed. Check that the notebook has internet.")


def start_ollama() -> subprocess.Popen:
    print("[ollama] starting server ...", flush=True)
    proc = subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 120
    while time.time() < deadline:
        try:
            urllib.request.urlopen(OLLAMA_HOST + "/api/tags", timeout=2)
            return proc
        except Exception:
            time.sleep(1)
    raise RuntimeError("Ollama did not start in time")


def create_ollama_model(model_path: Path) -> None:
    print("[ollama] importing the GGUF model (one-time, a minute or two) ...", flush=True)
    modelfile = model_path.parent / "Modelfile"
    modelfile.write_text("FROM " + model_path.as_posix() + "\n", encoding="utf-8")
    res = subprocess.run(
        ["ollama", "create", OLLAMA_MODEL, "-f", str(modelfile)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError("Ollama could not import the model: " + (res.stderr or "")[-500:])


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def _pick_gguf(files: list[str]) -> str | None:
    gg = [f for f in files if f.lower().endswith(".gguf") and "0000" not in f]
    for key in ("Q4_K_M", "Q4_K", "Q4"):
        hit = [f for f in gg if key in f]
        if hit:
            return hit[0]
    return gg[0] if gg else None


def find_model() -> tuple[Path, str]:
    from huggingface_hub import HfApi, hf_hub_download

    # 1. reuse a model downloaded earlier in this notebook session
    if MODELS_DIR.exists():
        existing = sorted(
            (p for p in MODELS_DIR.rglob("*.gguf") if "0000" not in p.name),
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        if existing:
            return existing[0], existing[0].name

    api = HfApi()
    repos = [os.environ.get("MODEL_REPO")] if os.environ.get("MODEL_REPO") else CANDIDATE_REPOS
    for repo in repos:
        if not repo:
            continue
        try:
            files = api.list_repo_files(repo)
            filename = os.environ.get("MODEL_FILE") or _pick_gguf(list(files))
            if not filename:
                continue
            print(f"[model] downloading {repo}/{filename} ...", flush=True)
            path = hf_hub_download(repo_id=repo, filename=filename, local_dir=str(MODELS_DIR))
            return Path(path), filename
        except Exception as exc:  # noqa: BLE001
            print(f"[model] {repo} failed: {exc}", flush=True)

    raise RuntimeError(
        "Could not find the abliterated GGUF model. "
        "Set MODEL_REPO (and optionally MODEL_FILE) to a Hugging Face repo that has .gguf files."
    )


# --------------------------------------------------------------------------
# tunnel
# --------------------------------------------------------------------------
def download_cloudflared() -> Path:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    exe = BIN_DIR / "cloudflared"
    if exe.exists():
        return exe
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    print("[tunnel] downloading cloudflared ...", flush=True)
    urllib.request.urlretrieve(url, exe)
    exe.chmod(0o755)
    return exe


def _try_tunnel(exe: Path, extra: list[str]) -> tuple[subprocess.Popen, str | None, str]:
    proc = subprocess.Popen(
        [str(exe), "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate", *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    found = threading.Event()
    holder: dict[str, str] = {}
    tail: list[str] = []

    def reader(stream) -> None:
        for line in stream:
            line = line.rstrip()
            if len(tail) < 60:
                tail.append(line)
                print("[cloudflared] " + line[:300], flush=True)
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m and "url" not in holder:
                holder["url"] = m.group(0)
                found.set()

    assert proc.stdout is not None and proc.stderr is not None
    threading.Thread(target=reader, args=(proc.stdout,), daemon=True).start()
    threading.Thread(target=reader, args=(proc.stderr,), daemon=True).start()
    found.wait(60)
    return proc, holder.get("url"), "\n".join(tail)


def start_tunnel() -> tuple[subprocess.Popen | None, str | None]:
    exe = download_cloudflared()
    for extra in ([], ["--protocol", "http2"]):
        print(f"[tunnel] starting cloudflared {extra or ''}".strip(), flush=True)
        proc, url, tail = _try_tunnel(exe, extra)
        if url:
            return proc, url
        print("[tunnel] no URL from cloudflared, trying next option", flush=True)
        try:
            proc.terminate()
        except Exception:
            pass
        if tail:
            print("[tunnel] last output:\n" + tail, flush=True)
    return None, None


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> None:
    ensure_deps()
    model_path, model_name = find_model()
    ensure_ollama()
    start_ollama()
    create_ollama_model(model_path)
    token = secrets.token_urlsafe(9)

    os.environ["BRIDGE_TOKEN"] = token
    os.environ["MODEL_PATH"] = str(model_path)
    os.environ["MODEL_NAME"] = f"{model_name} (Ollama)"
    os.environ["OLLAMA_URL"] = OLLAMA_HOST
    os.environ["OLLAMA_MODEL"] = OLLAMA_MODEL
    os.environ.setdefault("IDLE_TIMEOUT_MIN", "30")
    os.environ.setdefault("N_CTX", "8192")

    sys.path.insert(0, str(HERE))
    import uvicorn

    import server  # noqa: E402

    config = uvicorn.Config(server.app, host="127.0.0.1", port=PORT, log_level="warning")
    uvicorn_server = uvicorn.Server(config)
    threading.Thread(target=uvicorn_server.run, daemon=True).start()

    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/status", timeout=1)
            break
        except Exception:
            time.sleep(0.3)

    tunnel_proc, url = start_tunnel()
    if not url:
        print("[tunnel] cloudflared did not report a URL. Is the notebook's Internet switch on?", flush=True)
        if tunnel_proc is not None:
            tunnel_proc.terminate()
        return

    link = f"{url}/?t={token}"
    print("\n" + "=" * 68)
    print(" KAGGLE AI MOBILE BRIDGE IS RUNNING")
    print(" Open this link on your phone:")
    print("   " + link)
    print()
    print(" Keep this notebook cell running while you chat.")
    print(" In the app: Settings (gear) > End session (save GPU).")
    print("=" * 68 + "\n", flush=True)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("[bridge] interrupted - stopping", flush=True)
        tunnel_proc.terminate()


if __name__ == "__main__":
    main()
