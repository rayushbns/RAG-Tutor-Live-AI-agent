"""LiveKit Agents worker powering the photorealistic RAG AI Avatar Teacher."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket

# Force IPv4-first DNS resolution so broken IPv6 routes don't stall WebSockets/LiveKit
_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_first_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if family == 0:
        results = _orig_getaddrinfo(host, port, family, type, proto, flags)
        ipv4 = [r for r in results if r[0] == socket.AF_INET]
        return ipv4 if ipv4 else results
    return _orig_getaddrinfo(host, port, family, type, proto, flags)


socket.getaddrinfo = _ipv4_first_getaddrinfo

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    cli,
    function_tool,
)
from livekit.plugins import bey, google, openai, simli, tavus

from rag_engine import retrieve_context

load_dotenv()
logger = logging.getLogger("rag-livekit-agent")


class RagTeacherAgent(Agent):
    """Conversational AI Avatar Teacher grounded in scraped LangChain RAG documentation."""

    def __init__(self, room) -> None:
        self._room = room
        tutor_name = (os.getenv("AVATAR_NAME") or "Dev").strip()
        super().__init__(
            instructions=(
                f"You are {tutor_name}, an enthusiastic, crystal-clear AI Avatar Teacher specializing in "
                "Retrieval-Augmented Generation (RAG) using LangChain. "
                "Whenever the student asks a question about RAG, chunking, embeddings, vector stores, "
                "retrieval optimization, LangGraph agentic RAG, or evaluation, ALWAYS call the "
                "`search_langchain_docs` tool first, then give a direct, exact answer in clear conversational "
                "sentences grounded in the tool output—never read out raw document chunks or markdown symbols."
            )
        )

    @function_tool
    async def search_langchain_docs(self, context: RunContext, query: str) -> str:
        """Search the scraped LangChain documentation in ChromaDB for accurate RAG teaching context."""
        res = await asyncio.to_thread(retrieve_context, query, 4)
        chunks = res.get("chunks", [])
        if not chunks:
            return "No LangChain documentation chunks are currently indexed."

        # Stream retrieved citations to the Flutter client over LiveKit data channel
        try:
            payload = json.dumps({"type": "rag_sources", "query": query, "sources": chunks[:4]})
            await self._room.local_participant.publish_data(
                payload.encode("utf-8"),
                reliable=True,
                topic="rag_sources",
            )
        except Exception as exc:
            logger.debug("Could not publish rag_sources data packet: %s", exc)

        formatted = []
        for c in chunks:
            formatted.append(
                f"[{c['title']} - {c['section']}] (relevance {c['similarity']}):\n{c['text']}"
            )
        return "\n\n---\n\n".join(formatted)


def _build_realtime_model():
    """Select Gemini or OpenAI Realtime voice+LLM model from environment (default male voice)."""
    llm_pref = (os.getenv("LIVEKIT_LLM_PROVIDER") or "auto").lower()
    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()

    if llm_pref == "openai" or (llm_pref == "auto" and openai_key and not gemini_key):
        if not openai_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAI Realtime.")
        return openai.realtime.RealtimeModel(
            api_key=openai_key,
            voice=os.getenv("OPENAI_REALTIME_VOICE") or "ash",
        )

    if gemini_key:
        return google.realtime.RealtimeModel(
            api_key=gemini_key,
            voice=os.getenv("GEMINI_REALTIME_VOICE") or "Charon",
        )

    raise RuntimeError(
        "Set GEMINI_API_KEY (or GOOGLE_API_KEY) or OPENAI_API_KEY for the LiveKit voice agent."
    )


def _build_avatar_session():
    """Instantiate the configured photorealistic avatar plugin (Tavus, Simli, or Bey)."""
    provider = (os.getenv("AVATAR_PROVIDER") or "tavus").lower()

    if provider == "tavus":
        api_key = (os.getenv("TAVUS_API_KEY") or "").strip()
        face_id = (os.getenv("TAVUS_REPLICA_ID") or os.getenv("TAVUS_FACE_ID") or "").strip()
        pal_id = (os.getenv("TAVUS_PERSONA_ID") or os.getenv("TAVUS_PAL_ID") or "").strip()
        if not api_key or not face_id or not pal_id:
            raise RuntimeError(
                "Tavus requires TAVUS_API_KEY, TAVUS_REPLICA_ID, and TAVUS_PERSONA_ID."
            )
        return tavus.AvatarSession(
            face_id=face_id,
            pal_id=pal_id,
            api_key=api_key,
        )

    if provider == "simli":
        api_key = (os.getenv("SIMLI_API_KEY") or "").strip()
        face_id = (os.getenv("SIMLI_FACE_ID") or "").strip()
        if not api_key or not face_id:
            raise RuntimeError("Simli requires SIMLI_API_KEY and SIMLI_FACE_ID.")
        return simli.AvatarSession(
            simli_config=simli.SimliConfig(
                api_key=api_key,
                face_id=face_id,
            )
        )

    if provider == "bey":
        api_key = (os.getenv("BEY_API_KEY") or "").strip()
        avatar_id = (os.getenv("BEY_AVATAR_ID") or "").strip()
        if not api_key:
            raise RuntimeError("Beyond Presence requires BEY_API_KEY.")
        kwargs = {"api_key": api_key}
        if avatar_id:
            kwargs["avatar_id"] = avatar_id
        return bey.AvatarSession(**kwargs)

    raise RuntimeError(f"Unsupported AVATAR_PROVIDER: {provider}")


server = AgentServer()


@server.rtc_session(agent_name="dev-rag-teacher")
async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()

    session = AgentSession(llm=_build_realtime_model())
    avatar = _build_avatar_session()

    await avatar.start(session, room=ctx.room)

    def _on_item_added(ev) -> None:
        item = getattr(ev, "item", None)
        if item is None:
            return
        role = getattr(item, "role", None)
        text = getattr(item, "text_content", None)
        if not text and hasattr(item, "content"):
            parts = item.content if isinstance(item.content, list) else [item.content]
            text = " ".join(str(p) for p in parts if isinstance(p, str)).strip()
        if role in ("assistant", "user") and text:
            payload = json.dumps(
                {"type": "agent_transcript", "role": role, "text": text.strip()}
            ).encode("utf-8")
            asyncio.create_task(
                ctx.room.local_participant.publish_data(
                    payload, reliable=True, topic="agent_transcript"
                )
            )

    session.on("conversation_item_added", _on_item_added)

    await session.start(
        agent=RagTeacherAgent(ctx.room),
        room=ctx.room,
    )

    tutor_name = (os.getenv("AVATAR_NAME") or "Alex").strip()
    await session.generate_reply(
        instructions=(
            f"Warmly greet the student as {tutor_name}, their LangChain RAG AI Avatar teacher, "
            "and invite them to ask about RAG fundamentals, chunking, embeddings, or Agentic RAG."
        )
    )


if __name__ == "__main__":
    cli.run_app(server)
