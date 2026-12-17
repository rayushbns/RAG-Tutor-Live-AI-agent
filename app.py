"""FastAPI server for the LangChain RAG Teacher & LiveKit AI Avatar application."""

from __future__ import annotations

import asyncio
import atexit
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Any

# Force IPv4-first DNS resolution so broken IPv6 routes don't stall API calls
_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_first_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if family == 0:
        results = _orig_getaddrinfo(host, port, family, type, proto, flags)
        ipv4 = [r for r in results if r[0] == socket.AF_INET]
        return ipv4 if ipv4 else results
    return _orig_getaddrinfo(host, port, family, type, proto, flags)


socket.getaddrinfo = _ipv4_first_getaddrinfo

import requests as http_requests
import uvicorn
from dotenv import load_dotenv, set_key
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from livekit import api as lk_api
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from rag_engine import (
    CURRICULUM,
    get_quiz_question,
    get_system_overview,
    grade_quiz_answer,
    retrieve_context,
    teach_with_rag,
)
from scraper import get_chroma_collection, scrape_and_index

ENV_PATH = BASE_DIR / ".env"
FLUTTER_WEB_DIR = BASE_DIR / "flutter_app" / "build" / "web"

load_dotenv(ENV_PATH)

app = FastAPI(
    title="LangChain RAG Teacher & LiveKit AI Avatar API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def no_cache_flutter_assets(request: Request, call_next):
    """Prevent stale Flutter Web service-worker/browser caching on non-API routes."""
    response = await call_next(request)
    if not request.url.path.startswith(("/api/", "/docs", "/redoc", "/openapi.json")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


# ---------- Pydantic Request Models ----------

class AskRequest(BaseModel):
    question: str = ""
    settings: dict[str, Any] | None = None
    topic: str | None = None
    history: list[dict[str, str]] | None = None
    top_k: int = Field(default=5, ge=1, le=12)


class LessonRequest(BaseModel):
    settings: dict[str, Any] | None = None


class QuizGradeRequest(BaseModel):
    quiz_id: str = "q1"
    selected_index: int = 0
    settings: dict[str, Any] | None = None


class SearchChunksRequest(BaseModel):
    query: str = ""
    top_k: int = Field(default=6, ge=1, le=15)


class ScrapeRequest(BaseModel):
    urls: list[str] | str | None = None
    reset: bool = False
    crawl_links: bool = False
    max_pages: int = Field(default=20, ge=1, le=35)


class LiveKitTokenRequest(BaseModel):
    room: str | None = None
    identity: str | None = None
    auto_start_agent: bool = True


class TavusEndRequest(BaseModel):
    room: str = ""
    conversation_id: str = ""


# ---------- Shared Runtime State ----------

_SCRAPE_LOCK = threading.Lock()
_SCRAPE_STATE: dict[str, Any] = {
    "running": False,
    "status": "idle",
    "current": 0,
    "total": 0,
    "current_url": "",
    "pages_done": 0,
    "chunks_indexed": 0,
    "last_result": None,
    "error": None,
}

_AGENT_LOCK = threading.Lock()
_AGENT_PROC: subprocess.Popen | None = None
_AGENT_LAST_ERROR: str | None = None
_TAVUS_CONVERSATIONS: dict[str, str] = {}


def _run_scrape_worker(
    urls: list[str] | None, reset_collection: bool, crawl_links: bool, max_pages: int
) -> None:
    def on_progress(info: dict[str, Any]) -> None:
        _SCRAPE_STATE.update(
            {
                "status": info.get("status", "scraping"),
                "current": info.get("current", _SCRAPE_STATE["current"]),
                "total": info.get("total", _SCRAPE_STATE["total"]),
                "current_url": info.get("current_url", ""),
                "pages_done": info.get(
                    "pages_done", info.get("pages_scraped", _SCRAPE_STATE["pages_done"])
                ),
                "chunks_indexed": info.get("chunks_indexed", _SCRAPE_STATE["chunks_indexed"]),
            }
        )

    try:
        result = scrape_and_index(
            urls=urls,
            reset_collection=reset_collection,
            crawl_discovered_links=crawl_links,
            max_pages=max_pages,
            progress_cb=on_progress,
        )
        _SCRAPE_STATE["last_result"] = result
        _SCRAPE_STATE["status"] = "completed"
        _SCRAPE_STATE["error"] = None
    except Exception as exc:
        _SCRAPE_STATE["status"] = "error"
        _SCRAPE_STATE["error"] = str(exc)
    finally:
        _SCRAPE_STATE["running"] = False


def _livekit_readiness() -> dict[str, Any]:
    lk_url = (os.getenv("LIVEKIT_URL") or "").strip()
    lk_key = (os.getenv("LIVEKIT_API_KEY") or "").strip()
    lk_secret = (os.getenv("LIVEKIT_API_SECRET") or "").strip()
    avatar_provider = (os.getenv("AVATAR_PROVIDER") or "tavus").strip().lower()
    tavus_voice_source = (os.getenv("TAVUS_VOICE_SOURCE") or "realtime").strip()
    llm_ok = bool(
        (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    )

    avatar_ok = False
    missing: list[str] = []
    if not lk_url:
        missing.append("LIVEKIT_URL")
    if not lk_key:
        missing.append("LIVEKIT_API_KEY")
    if not lk_secret:
        missing.append("LIVEKIT_API_SECRET")
    if not llm_ok and not (avatar_provider == "tavus" and tavus_voice_source == "tavus_full"):
        missing.append("GEMINI_API_KEY or OPENAI_API_KEY")

    if avatar_provider == "tavus":
        if not (os.getenv("TAVUS_API_KEY") or "").strip():
            missing.append("TAVUS_API_KEY")
        if not (os.getenv("TAVUS_REPLICA_ID") or "").strip():
            missing.append("TAVUS_REPLICA_ID")
        if not (os.getenv("TAVUS_PERSONA_ID") or "").strip():
            missing.append("TAVUS_PERSONA_ID")
        avatar_ok = all(
            (os.getenv(k) or "").strip()
            for k in ("TAVUS_API_KEY", "TAVUS_REPLICA_ID", "TAVUS_PERSONA_ID")
        )
    elif avatar_provider == "simli":
        if not (os.getenv("SIMLI_API_KEY") or "").strip():
            missing.append("SIMLI_API_KEY")
        if not (os.getenv("SIMLI_FACE_ID") or "").strip():
            missing.append("SIMLI_FACE_ID")
        avatar_ok = all((os.getenv(k) or "").strip() for k in ("SIMLI_API_KEY", "SIMLI_FACE_ID"))
    elif avatar_provider == "bey":
        if not (os.getenv("BEY_API_KEY") or "").strip():
            missing.append("BEY_API_KEY")
        avatar_ok = bool((os.getenv("BEY_API_KEY") or "").strip())

    agent_running = _AGENT_PROC is not None and _AGENT_PROC.poll() is None

    saved_fields = {
        "LIVEKIT_URL": bool(lk_url),
        "LIVEKIT_API_KEY": bool(lk_key),
        "LIVEKIT_API_SECRET": bool(lk_secret),
        "TAVUS_API_KEY": bool((os.getenv("TAVUS_API_KEY") or "").strip()),
        "TAVUS_REPLICA_ID": bool((os.getenv("TAVUS_REPLICA_ID") or "").strip()),
        "TAVUS_PERSONA_ID": bool((os.getenv("TAVUS_PERSONA_ID") or "").strip()),
        "SIMLI_API_KEY": bool((os.getenv("SIMLI_API_KEY") or "").strip()),
        "SIMLI_FACE_ID": bool((os.getenv("SIMLI_FACE_ID") or "").strip()),
        "BEY_API_KEY": bool((os.getenv("BEY_API_KEY") or "").strip()),
        "GEMINI_API_KEY": bool((os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()),
        "OPENAI_API_KEY": bool((os.getenv("OPENAI_API_KEY") or "").strip()),
    }

    return {
        "configured": bool(
            lk_url
            and lk_key
            and lk_secret
            and avatar_ok
            and (llm_ok or (avatar_provider == "tavus" and tavus_voice_source == "tavus_full"))
        ),
        "livekit_url": lk_url,
        "avatar_provider": avatar_provider,
        "tavus_voice_source": tavus_voice_source,
        "gemini_voice": (os.getenv("GEMINI_REALTIME_VOICE") or "Charon").strip(),
        "openai_voice": (os.getenv("OPENAI_REALTIME_VOICE") or "ash").strip(),
        "tavus_replica_id": (os.getenv("TAVUS_REPLICA_ID") or "").strip(),
        "tavus_persona_id": (os.getenv("TAVUS_PERSONA_ID") or "").strip(),
        "simli_face_id": (os.getenv("SIMLI_FACE_ID") or "").strip(),
        "bey_avatar_id": (os.getenv("BEY_AVATAR_ID") or "").strip(),
        "saved_fields": saved_fields,
        "agent_running": agent_running,
        "agent_error": _AGENT_LAST_ERROR,
        "missing": missing,
    }


def _start_agent_process() -> dict[str, Any]:
    global _AGENT_PROC, _AGENT_LAST_ERROR
    with _AGENT_LOCK:
        if _AGENT_PROC is not None and _AGENT_PROC.poll() is None:
            return {"started": True, "already_running": True, "pid": _AGENT_PROC.pid}
        _AGENT_LAST_ERROR = None
        env = os.environ.copy()
        log_dir = BASE_DIR / "data"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "livekit_agent.log"
        log_file = open(log_path, "w", encoding="utf-8")
        _AGENT_PROC = subprocess.Popen(
            [sys.executable, str(BASE_DIR / "livekit_agent.py"), "dev"],
            cwd=str(BASE_DIR),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        time.sleep(0.9)
        if _AGENT_PROC.poll() is not None:
            log_file.close()
            try:
                err = log_path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                err = "Agent exited early"
            _AGENT_LAST_ERROR = err.strip()[-500:] or "Agent exited early"
            return {"started": False, "error": _AGENT_LAST_ERROR}
        return {"started": True, "already_running": False, "pid": _AGENT_PROC.pid}


# ---------- API Endpoints ----------

@app.get("/api/status")
async def api_status():
    overview = await asyncio.to_thread(get_system_overview)
    overview["scrape_state"] = dict(_SCRAPE_STATE)
    return overview


@app.post("/api/ask")
async def api_ask(payload: AskRequest):
    question = payload.question.strip()
    if not question:
        return JSONResponse({"error": "Please enter a question for Dev."}, status_code=400)

    return await asyncio.to_thread(
        teach_with_rag,
        question=question,
        settings=payload.settings,
        topic=payload.topic,
        history=payload.history,
        top_k=payload.top_k,
    )


@app.post("/api/lesson/{lesson_id}")
async def api_lesson(lesson_id: str, payload: LessonRequest | None = None):
    lesson = next((item for item in CURRICULUM if item["id"] == lesson_id), None)
    if not lesson:
        return JSONResponse({"error": "Lesson not found."}, status_code=404)

    result = await asyncio.to_thread(
        teach_with_rag,
        question=lesson["query"],
        settings=payload.settings if payload else None,
        topic=lesson.get("topic"),
        lesson=lesson,
        top_k=5,
    )
    result["lesson"] = lesson
    return result


@app.get("/api/quiz")
async def api_quiz_get(index: int = Query(default=0)):
    return await asyncio.to_thread(get_quiz_question, index)


@app.post("/api/quiz/grade")
async def api_quiz_grade(payload: QuizGradeRequest):
    return await asyncio.to_thread(
        grade_quiz_answer,
        payload.quiz_id,
        payload.selected_index,
        settings=payload.settings,
    )


@app.post("/api/search_chunks")
async def api_search_chunks(payload: SearchChunksRequest):
    query = payload.query.strip()
    if not query:
        return {"chunks": [], "retrieval_ms": 0}
    return await asyncio.to_thread(retrieve_context, query, top_k=payload.top_k)


@app.get("/api/pages")
async def api_pages():
    def _build_pages() -> dict[str, Any]:
        overview = get_system_overview()
        col = get_chroma_collection()
        sample = col.peek(limit=8)
        samples = []
        docs = sample.get("documents") or []
        metas = sample.get("metadatas") or []
        for i, doc in enumerate(docs):
            meta = metas[i] if i < len(metas) and metas[i] else {}
            samples.append(
                {
                    "title": meta.get("title", "LangChain Docs"),
                    "section": meta.get("section", "Overview"),
                    "html_url": meta.get("html_url", ""),
                    "topic": meta.get("topic", "rag_core"),
                    "preview": doc[:320] + ("..." if len(doc) > 320 else ""),
                }
            )
        return {
            "total_pages": overview["total_pages"],
            "total_chunks": overview["total_chunks"],
            "updated_at": overview["updated_at"],
            "pages": overview["pages"],
            "sample_chunks": samples,
        }

    return await asyncio.to_thread(_build_pages)


@app.post("/api/scrape")
async def api_scrape(payload: ScrapeRequest | None = None):
    if _SCRAPE_STATE["running"]:
        return JSONResponse(
            {"message": "Scrape already in progress.", "scrape_state": _SCRAPE_STATE},
            status_code=409,
        )

    req = payload or ScrapeRequest()
    raw_urls = req.urls or []
    if isinstance(raw_urls, str):
        raw_urls = [u.strip() for u in raw_urls.splitlines() if u.strip()]

    with _SCRAPE_LOCK:
        _SCRAPE_STATE.update(
            {
                "running": True,
                "status": "starting",
                "current": 0,
                "total": req.max_pages,
                "current_url": "",
                "pages_done": 0,
                "chunks_indexed": 0,
                "error": None,
            }
        )
        t = threading.Thread(
            target=_run_scrape_worker,
            args=(raw_urls or None, req.reset, req.crawl_links, req.max_pages),
            daemon=True,
        )
        t.start()

    return {"message": "Scrape started.", "scrape_state": _SCRAPE_STATE}


@app.get("/api/scrape/status")
async def api_scrape_status():
    return dict(_SCRAPE_STATE)


@app.get("/api/livekit/status")
async def api_livekit_status():
    return _livekit_readiness()


@app.post("/api/livekit/config")
async def api_livekit_config(request: Request):
    global _AGENT_PROC
    data = await request.json() if (await request.body()) else {}
    if not isinstance(data, dict):
        data = {}

    allowed_keys = (
        "LIVEKIT_URL",
        "LIVEKIT_API_KEY",
        "LIVEKIT_API_SECRET",
        "AVATAR_PROVIDER",
        "AVATAR_NAME",
        "TAVUS_VOICE_SOURCE",
        "LIVEKIT_LLM_PROVIDER",
        "GEMINI_REALTIME_VOICE",
        "OPENAI_REALTIME_VOICE",
        "TAVUS_API_KEY",
        "TAVUS_REPLICA_ID",
        "TAVUS_PERSONA_ID",
        "SIMLI_API_KEY",
        "SIMLI_FACE_ID",
        "BEY_API_KEY",
        "BEY_AVATAR_ID",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
    )
    if not ENV_PATH.exists():
        ENV_PATH.write_text("", encoding="utf-8")

    changed = False
    for k in allowed_keys:
        if k in data and data[k] is not None:
            val = str(data[k]).strip()
            if val or k in ("BEY_AVATAR_ID", "AVATAR_PROVIDER", "LIVEKIT_LLM_PROVIDER"):
                if os.environ.get(k) != val:
                    changed = True
                os.environ[k] = val
                set_key(str(ENV_PATH), k, val)

    if changed:
        with _AGENT_LOCK:
            if _AGENT_PROC is not None and _AGENT_PROC.poll() is None:
                _AGENT_PROC.terminate()
                _AGENT_PROC = None

    return {"saved": True, "status": _livekit_readiness()}


@app.post("/api/livekit/agent/start")
async def api_livekit_agent_start():
    info = _livekit_readiness()
    if not info["configured"]:
        return JSONResponse(
            {
                "error": f"Missing LiveKit/Avatar settings: {', '.join(info['missing'])}",
                "status": info,
            },
            status_code=400,
        )
    res = await asyncio.to_thread(_start_agent_process)
    return JSONResponse(
        {"agent": res, "status": _livekit_readiness()},
        status_code=200 if res.get("started") else 500,
    )


@app.post("/api/livekit/agent/stop")
async def api_livekit_agent_stop():
    global _AGENT_PROC
    with _AGENT_LOCK:
        if _AGENT_PROC is not None and _AGENT_PROC.poll() is None:
            _AGENT_PROC.terminate()
            _AGENT_PROC = None
    return {"stopped": True, "status": _livekit_readiness()}


@app.post("/api/livekit/token")
async def api_livekit_token(payload: LiveKitTokenRequest | None = None):
    info = _livekit_readiness()
    if not info["configured"]:
        return JSONResponse(
            {
                "error": f"LiveKit Avatar not configured yet. Missing: {', '.join(info['missing'])}",
                "status": info,
            },
            status_code=400,
        )

    req = payload or LiveKitTokenRequest()
    room_name = (req.room or f"rag-dev-{uuid.uuid4().hex[:8]}").strip()
    identity = (req.identity or f"student-{uuid.uuid4().hex[:6]}").strip()
    tavus_voice_source = info.get("tavus_voice_source", "realtime")
    direct_tavus = (
        info["avatar_provider"] == "tavus"
        and tavus_voice_source in ("tavus_echo", "tavus_full")
    )

    conversation_id = None
    if direct_tavus:
        tavus_token = (
            lk_api.AccessToken(os.getenv("LIVEKIT_API_KEY"), os.getenv("LIVEKIT_API_SECRET"))
            .with_identity("tavus-avatar-agent")
            .with_name("tavus-avatar-agent")
            .with_grants(
                lk_api.VideoGrants(
                    room_join=True,
                    room=room_name,
                    can_publish=True,
                    can_subscribe=True,
                    can_publish_data=True,
                )
            )
            .to_jwt()
        )
        tavus_payload: dict[str, Any] = {
            "pal_id": (os.getenv("TAVUS_PERSONA_ID") or os.getenv("TAVUS_PAL_ID") or "").strip(),
            "face_id": (os.getenv("TAVUS_REPLICA_ID") or os.getenv("TAVUS_FACE_ID") or "").strip(),
            "conversation_name": f"rag_teacher_{room_name}",
            "properties": {
                "livekit_ws_url": os.getenv("LIVEKIT_URL"),
                "livekit_room_token": tavus_token,
            },
        }
        if tavus_voice_source == "tavus_full":
            tavus_payload["conversational_context"] = (
                "You are Dev, an enthusiastic AI Avatar Teacher specializing in Retrieval-Augmented Generation (RAG) "
                "using LangChain (document loaders, RecursiveCharacterTextSplitter chunking, embeddings, "
                "vector stores like ChromaDB, hybrid search/MMR/reranking, and LangGraph Agentic RAG)."
            )
        try:
            t_resp = await asyncio.to_thread(
                http_requests.post,
                "https://tavusapi.com/v2/conversations",
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": (os.getenv("TAVUS_API_KEY") or "").strip(),
                },
                json=tavus_payload,
                timeout=20,
            )
            if not t_resp.ok:
                return JSONResponse(
                    {"error": f"Tavus API error ({t_resp.status_code}): {t_resp.text}"},
                    status_code=500,
                )
            conversation_id = t_resp.json().get("conversation_id")
            if conversation_id:
                _TAVUS_CONVERSATIONS[room_name] = conversation_id
        except Exception as exc:
            return JSONResponse(
                {"error": f"Failed to start Tavus conversation: {exc}"},
                status_code=500,
            )
    else:
        if req.auto_start_agent and not info["agent_running"]:
            start_res = await asyncio.to_thread(_start_agent_process)
            if not start_res.get("started"):
                return JSONResponse(
                    {"error": start_res.get("error", "Failed to start LiveKit agent")},
                    status_code=500,
                )

    token_builder = (
        lk_api.AccessToken(os.getenv("LIVEKIT_API_KEY"), os.getenv("LIVEKIT_API_SECRET"))
        .with_identity(identity)
        .with_name("Student")
        .with_grants(
            lk_api.VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
    )
    if not direct_tavus:
        token_builder = token_builder.with_room_config(
            lk_api.RoomConfiguration(
                agents=[lk_api.RoomAgentDispatch(agent_name="dev-rag-teacher")]
            )
        )

    return {
        "token": token_builder.to_jwt(),
        "url": os.getenv("LIVEKIT_URL"),
        "room": room_name,
        "avatar_provider": info["avatar_provider"],
        "tavus_voice_source": tavus_voice_source,
        "conversation_id": conversation_id,
    }


@app.post("/api/livekit/tavus/end")
async def api_livekit_tavus_end(payload: TavusEndRequest | None = None):
    req = payload or TavusEndRequest()
    room_name = req.room.strip()
    conv_id = (req.conversation_id or _TAVUS_CONVERSATIONS.pop(room_name, None) or "").strip()
    _TAVUS_CONVERSATIONS.pop(room_name, None)
    if conv_id:
        try:
            await asyncio.to_thread(
                http_requests.post,
                f"https://tavusapi.com/v2/conversations/{conv_id}/end",
                headers={"x-api-key": (os.getenv("TAVUS_API_KEY") or "").strip()},
                json={},
                timeout=10,
            )
        except Exception:
            pass
    return {"ended": True, "conversation_id": conv_id}


# ---------- Flutter Web Static Host (must be registered after /api routes) ----------

@app.get("/")
async def index():
    index_file = FLUTTER_WEB_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    return JSONResponse(
        {"error": "Flutter web build not found. Run 'flutter build web' inside flutter_app/."},
        status_code=503,
    )


@app.get("/{asset_path:path}")
async def serve_flutter_assets(asset_path: str):
    if asset_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found")
    candidate = (FLUTTER_WEB_DIR / asset_path).resolve()
    try:
        candidate.relative_to(FLUTTER_WEB_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=404, detail="Not found")
    if FLUTTER_WEB_DIR.exists() and candidate.is_file():
        return FileResponse(candidate)
    index_file = FLUTTER_WEB_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    raise HTTPException(status_code=404, detail="Not found")


def _pick_available_port(host: str = "127.0.0.1", preferred: int = 5000) -> int:
    for port in range(preferred, preferred + 15):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


def _cleanup_agent() -> None:
    global _AGENT_PROC
    with _AGENT_LOCK:
        if _AGENT_PROC is not None and _AGENT_PROC.poll() is None:
            try:
                _AGENT_PROC.terminate()
            except Exception:
                pass
            _AGENT_PROC = None


atexit.register(_cleanup_agent)


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    preferred_port = int(os.getenv("PORT", "5000"))
    port = _pick_available_port(host, preferred_port)
    url = f"http://{host}:{port}"
    print(f"\n  Dev · LangChain RAG Teacher running at: {url}\n  Swagger API Docs: {url}/docs\n", flush=True)
    if os.getenv("NO_BROWSER", "").strip() != "1":
        t = threading.Timer(1.3, lambda: webbrowser.open(url))
        t.daemon = True
        t.start()
    uvicorn.run(app, host=host, port=port)
