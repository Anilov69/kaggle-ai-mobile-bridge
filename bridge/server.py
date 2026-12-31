"""Kaggle AI Mobile Bridge — FastAPI server.

Runs inside the Kaggle notebook (or anywhere with llama-cpp-python).
Serves the mobile web app from ../web and an OpenAI-ish chat API with
*resumable* SSE streaming: generation is a server-side job, so a phone
reconnect never loses tokens.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
WEB_DIR = HERE.parent / "web"

TOKEN = os.environ.get("BRIDGE_TOKEN", "")
MODEL_PATH = os.environ.get("MODEL_PATH", "")
MODEL_NAME = os.environ.get("MODEL_NAME", "")
N_CTX = int(os.environ.get("N_CTX", "8192"))
N_GPU_LAYERS = int(os.environ.get("N_GPU_LAYERS", "-1"))
IDLE_TIMEOUT_MIN = float(os.environ.get("IDLE_TIMEOUT_MIN", "30"))
OLLAMA_URL = os.environ.get("OLLAMA_URL", "")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "")

state = {
    "model": None,
    "loading": True,
    "ready": False,
    "error": None,
    "last_activity": time.time(),
    "idle_timeout_min": IDLE_TIMEOUT_MIN,
    "closing": False,
}

JOBS: Dict[str, "Job"] = {}
MAX_JOBS = 60


class Job:
    def __init__(self) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.text = ""
        self.done = False
        self.stopped = False
        self.error: Optional[str] = None
        self.created = time.time()


def touch() -> None:
    state["last_activity"] = time.time()


def authorize(token_header: Optional[str] = None, token_query: str = "") -> None:
    if not TOKEN:
        return
    if (token_header or "") == TOKEN or (token_query or "") == TOKEN:
        return
    raise HTTPException(status_code=401, detail="Bad or missing access token")


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def load_model() -> None:
    try:
        if OLLAMA_URL:
            deadline = time.time() + 120
            while time.time() < deadline:
                try:
                    urllib.request.urlopen(OLLAMA_URL.rstrip("/") + "/api/tags", timeout=2)
                    break
                except Exception:
                    time.sleep(1)
            state["ready"] = True
            state["loading"] = False
            return

        from llama_cpp import Llama

        if not MODEL_PATH or not os.path.exists(MODEL_PATH):
            raise RuntimeError(f"model file not found: {MODEL_PATH!r}")

        state["model"] = Llama(
            model_path=MODEL_PATH,
            n_ctx=N_CTX,
            n_gpu_layers=N_GPU_LAYERS,
            chat_format=None,
            verbose=False,
        )
        state["ready"] = True
        state["loading"] = False
    except Exception as exc:  # noqa: BLE001
        state["error"] = f"{type(exc).__name__}: {exc}"
        state["loading"] = False


def _ollama_stream(messages: List[dict], temperature: float, max_tokens: int):
    """Yield text pieces from Ollama's streaming /api/chat."""
    payload = json.dumps(
        {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": True,
            "think": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": N_CTX,
            },
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL.rstrip("/") + "/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                j = json.loads(line)
            except Exception:
                continue
            if j.get("error"):
                raise RuntimeError(str(j["error"]))
            msg = j.get("message") or {}
            piece = msg.get("content") or msg.get("thinking") or ""
            if piece:
                yield piece
            if j.get("done"):
                break


def run_job(job: Job, messages: List[dict], temperature: float, max_tokens: int) -> None:
    try:
        if OLLAMA_URL:
            for piece in _ollama_stream(messages, temperature, max_tokens):
                if state["closing"] or job.stopped:
                    job.stopped = True
                    break
                job.text += piece
                touch()
            job.done = True
            return

        model = state["model"]
        if model is None:
            raise RuntimeError("model is not loaded")
        stream = model.create_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in stream:
            if state["closing"] or job.stopped:
                job.stopped = True
                break
            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            piece = delta.get("content") or ""
            if piece:
                job.text += piece
                touch()
        job.done = True
    except Exception as exc:  # noqa: BLE001
        job.error = f"{type(exc).__name__}: {exc}"
        job.done = True


# --------------------------------------------------------------------------
# app
# --------------------------------------------------------------------------
app = FastAPI(title="Kaggle AI Mobile Bridge", docs_url=None, redoc_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    temperature: float = 0.7
    max_tokens: int = 2048


class SettingsBody(BaseModel):
    idle_timeout_min: float


@app.get("/api/status")
async def status(x_bridge_token: Optional[str] = Header(default=None)):
    authorize(x_bridge_token)
    touch()
    active = sum(1 for j in JOBS.values() if not j.done)
    return {
        "ok": True,
        "ready": state["ready"],
        "loading": state["loading"],
        "error": state["error"],
        "model": MODEL_NAME or None,
        "idle_seconds": round(time.time() - state["last_activity"], 1),
        "idle_timeout_min": state["idle_timeout_min"],
        "active_jobs": active,
    }


@app.post("/api/chat")
async def chat(body: ChatRequest, x_bridge_token: Optional[str] = Header(default=None)):
    authorize(x_bridge_token)
    touch()
    if not state["ready"]:
        detail = state["error"] or "model is still loading"
        raise HTTPException(status_code=503, detail=detail)
    if not body.messages:
        raise HTTPException(status_code=400, detail="messages is empty")

    job = Job()
    JOBS[job.id] = job
    # prune old finished jobs
    if len(JOBS) > MAX_JOBS:
        for jid in sorted(JOBS, key=lambda k: JOBS[k].created)[: len(JOBS) - MAX_JOBS]:
            if JOBS[jid].done:
                JOBS.pop(jid, None)

    messages = [m.model_dump() for m in body.messages]
    threading.Thread(
        target=run_job,
        args=(job, messages, body.temperature, body.max_tokens),
        daemon=True,
    ).start()
    return {"id": job.id}


@app.post("/api/stop/{job_id}")
async def stop(job_id: str, x_bridge_token: Optional[str] = Header(default=None)):
    authorize(x_bridge_token)
    touch()
    job = JOBS.get(job_id)
    if job:
        job.stopped = True
    return {"ok": True}


@app.get("/api/stream/{job_id}")
async def stream(
    job_id: str,
    from_: int = Query(0, alias="from", ge=0),
    x_bridge_token: Optional[str] = Header(default=None),
    t: str = Query(default=""),
):
    authorize(x_bridge_token, t)
    touch()
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job")

    async def gen():
        index = from_
        last_ping = time.time()
        while True:
            current = len(job.text)
            if index < current:
                piece = job.text[index:current]
                index = current
                yield "event: token\ndata: " + json.dumps({"t": piece}) + "\n\n"
                touch()
            if job.done or state["closing"]:
                if job.error:
                    payload = json.dumps({"message": job.error})
                    yield "event: error\ndata: " + payload + "\n\n"
                else:
                    yield "event: done\ndata: " + json.dumps({"stopped": job.stopped}) + "\n\n"
                break
            if time.time() - last_ping > 15:
                yield ": ping\n\n"
                last_ping = time.time()
            await asyncio.sleep(0.05)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/session/stop")
async def session_stop(x_bridge_token: Optional[str] = Header(default=None)):
    authorize(x_bridge_token)
    state["closing"] = True
    for j in JOBS.values():
        j.stopped = True
    threading.Timer(0.4, lambda: os._exit(0)).start()
    return {"ok": True, "message": "shutting down"}


@app.get("/api/settings")
async def get_settings(x_bridge_token: Optional[str] = Header(default=None)):
    authorize(x_bridge_token)
    return {"idle_timeout_min": state["idle_timeout_min"]}


@app.post("/api/settings")
async def set_settings(body: SettingsBody, x_bridge_token: Optional[str] = Header(default=None)):
    authorize(x_bridge_token)
    state["idle_timeout_min"] = max(0.0, float(body.idle_timeout_min))
    touch()
    return {"idle_timeout_min": state["idle_timeout_min"]}


def _idle_monitor() -> None:
    while not state["closing"]:
        time.sleep(10)
        try:
            active = any(not j.done for j in JOBS.values())
            idle = time.time() - state["last_activity"]
            limit = state["idle_timeout_min"]
            if limit > 0 and idle > limit * 60 and not active:
                state["closing"] = True
                print(f"[bridge] idle for {idle:.0f}s — shutting down to save GPU hours", flush=True)
                time.sleep(0.3)
                os._exit(0)
        except Exception:  # noqa: BLE001
            pass


# start background threads on import (uvicorn imports this module once)
threading.Thread(target=load_model, daemon=True).start()
threading.Thread(target=_idle_monitor, daemon=True).start()

# static app last so /api/* routes win
app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
