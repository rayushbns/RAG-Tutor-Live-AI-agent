"""RAG retrieval, multi-backend LLM synthesis, curriculum lessons, and quiz engine."""

from __future__ import annotations

import json
import math
import os
import re
import socket
import time
from collections import Counter
from typing import Any

import httpx
import requests
import urllib3.util.connection as _urllib3_conn
from dotenv import load_dotenv

# Prefer IPv4 so broken/unroutable IPv6 records don't cause 120s connect stalls
_urllib3_conn.allowed_gai_family = lambda: socket.AF_INET

from scraper import (
    CHUNKS_CACHE_PATH,
    _CHROMA_LOCK,
    get_chroma_collection,
    load_scraped_index,
)

load_dotenv()

CURRICULUM = [
    {
        "id": "rag-fundamentals",
        "step": 1,
        "title": "What is RAG & Why Retrieval Matters",
        "subtitle": "Core architecture, grounding LLMs, and LangChain RAG patterns",
        "topic": "rag_core",
        "query": "What is Retrieval Augmented Generation RAG why retrieval matters patterns LangChain",
        "duration": "3 min",
        "key_takeaways": [
            "Why frozen LLM weights miss private or fresh knowledge",
            "Two-phase RAG: Indexing (offline) + Retrieval & Generation (runtime)",
            "2-step RAG vs Agentic RAG vs Hybrid RAG patterns",
        ],
    },
    {
        "id": "loaders-indexing",
        "step": 2,
        "title": "Document Loaders & Indexing Pipeline",
        "subtitle": "Loading web pages, PDFs, and structuring LangChain Document objects",
        "topic": None,
        "query": "Load documents Document page_content metadata document loaders indexing pipeline",
        "duration": "4 min",
        "key_takeaways": [
            "Anatomy of a LangChain Document (page_content + metadata)",
            "Using document loaders for web, PDF, and structured sources",
            "Preserving source URLs and section metadata for citations",
        ],
    },
    {
        "id": "chunking-strategies",
        "step": 3,
        "title": "Chunking & Text Splitting Strategies",
        "subtitle": "RecursiveCharacterTextSplitter, token, structure-aware, and semantic chunking",
        "topic": "chunking",
        "query": "Chunk documents RecursiveCharacterTextSplitter token splitting structure-aware semantic chunking small-to-big",
        "duration": "4 min",
        "key_takeaways": [
            "Why chunk boundaries control retrieval precision and recall",
            "RecursiveCharacterTextSplitter chunk_size and chunk_overlap tuning",
            "Structure-aware, semantic chunking, and small-to-big retrieval",
        ],
    },
    {
        "id": "embeddings-vectorstores",
        "step": 4,
        "title": "Embeddings & Vector Stores",
        "subtitle": "Turning text into dense vectors and semantic similarity search",
        "topic": None,
        "query": "Select embeddings model store chunks vector store semantic search similarity_search",
        "duration": "4 min",
        "key_takeaways": [
            "How embeddings encode semantic meaning into vector space",
            "Storing and querying vectors in Chroma / VectorStore integrations",
            "Matching embedding models consistently between index and query time",
        ],
    },
    {
        "id": "retrieval-optimization",
        "step": 5,
        "title": "Retrieval Optimization & Reranking",
        "subtitle": "Metadata filtering, query transformation, hybrid search, MMR, and reranking",
        "topic": "optimization",
        "query": "Improve retrieval quality metadata filtering query transformation hybrid search maximal marginal relevance MMR reranking",
        "duration": "5 min",
        "key_takeaways": [
            "Fixing low recall with query rewriting and multi-query retrieval",
            "Combining BM25 keyword search + dense vectors (Hybrid Search)",
            "Reducing redundancy with MMR and boosting precision via rerankers",
        ],
    },
    {
        "id": "agentic-rag",
        "step": 6,
        "title": "Agentic RAG, Routing & Evaluation",
        "subtitle": "LangGraph retrieval agents, multi-source routing, and LangSmith RAG evals",
        "topic": "agentic_rag",
        "query": "Agentic RAG LangGraph router knowledge base evaluate RAG retrieval tool calling",
        "duration": "5 min",
        "key_takeaways": [
            "Letting an agent decide when to retrieve vs answer directly",
            "Grading retrieved documents and rewriting poor queries in LangGraph",
            "Evaluating RAG quality (faithfulness, relevance, retrieval recall)",
        ],
    },
]

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
)

AVATAR_SYSTEM_PROMPT = """You are Dev, an enthusiastic, crystal-clear AI Avatar Teacher specializing in Retrieval-Augmented Generation (RAG) using LangChain.

Teaching rules:
1. Give a direct, exact answer to the student's question right away in the first 1-2 sentences—never dump raw document snippets or say "here are some chunks".
2. Synthesize the retrieved LangChain documentation into clear explanations with concise bullet points and a minimal, accurate Python snippet when helpful. Cite page titles naturally.
3. Keep your tone warm, conversational, and encouraging—as if speaking directly to a student on screen.
4. If the retrieved context doesn't cover a detail, state clearly what the scraped LangChain docs cover and what they don't.
"""


def _lexical_fallback_retrieve(query: str, top_k: int = 5, topic: str | None = None) -> list[dict[str, Any]]:
    """Low-memory TF-IDF cosine fallback over data/chunks_cache.json if ONNX runtime cannot allocate."""
    if not CHUNKS_CACHE_PATH.exists():
        return []
    try:
        items = json.loads(CHUNKS_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not items:
        return []

    q_tokens = re.findall(r"[a-z0-9_]+", query.lower())
    if not q_tokens:
        return []
    q_counts = Counter(q_tokens)
    n_docs = len(items)

    df: Counter[str] = Counter()
    doc_tokens_list: list[Counter[str]] = []
    for item in items:
        toks = Counter(re.findall(r"[a-z0-9_]+", item["text"].lower()))
        doc_tokens_list.append(toks)
        for t in q_counts:
            if t in toks:
                df[t] += 1

    scored: list[tuple[float, dict[str, Any]]] = []
    for item, d_counts in zip(items, doc_tokens_list):
        meta = item.get("meta") or {}
        if topic and meta.get("topic") != topic:
            topic_bonus = 0.0
        else:
            topic_bonus = 0.08 if topic else 0.0

        dot = 0.0
        d_norm = 0.0
        for term, q_tf in q_counts.items():
            idf = math.log((n_docs + 1) / (df[term] + 1)) + 1.0
            q_w = q_tf * idf
            d_w = d_counts.get(term, 0) * idf
            dot += q_w * d_w
        for cnt in d_counts.values():
            d_norm += cnt * cnt
        if dot <= 0 or d_norm <= 0:
            continue
        score = min(0.99, round((dot / (math.sqrt(d_norm) * math.sqrt(len(q_tokens)) + 1e-6)) + topic_bonus, 3))
        scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    # If topic filter gave too few results, keep best overall
    chunks: list[dict[str, Any]] = []
    for rank, (sim, item) in enumerate(scored[:top_k], start=1):
        meta = item.get("meta") or {}
        chunks.append(
            {
                "rank": rank,
                "text": item["text"],
                "title": meta.get("title", "LangChain Documentation"),
                "section": meta.get("section", "Overview"),
                "html_url": meta.get("html_url", "https://docs.langchain.com"),
                "topic": meta.get("topic", "rag_core"),
                "similarity": sim,
            }
        )
    return chunks


def retrieve_context(query: str, top_k: int = 5, topic: str | None = None) -> dict[str, Any]:
    """Retrieve the most relevant scraped LangChain doc chunks from ChromaDB (with low-memory fallback)."""
    t0 = time.perf_counter()
    try:
        with _CHROMA_LOCK:
            collection = get_chroma_collection()
            total_count = collection.count()
            if total_count == 0:
                return {
                    "chunks": [],
                    "retrieval_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "total_indexed_chunks": 0,
                }

            n_results = min(max(top_k, 1), total_count)
            query_kwargs: dict[str, Any] = {
                "query_texts": [query],
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"],
            }
            if topic:
                filtered = collection.query(where={"topic": topic}, **query_kwargs)
                if filtered.get("documents") and filtered["documents"][0]:
                    raw = filtered
                else:
                    raw = collection.query(**query_kwargs)
            else:
                raw = collection.query(**query_kwargs)
    except Exception:
        fallback_chunks = _lexical_fallback_retrieve(query, top_k=top_k, topic=topic)
        idx = load_scraped_index()
        return {
            "chunks": fallback_chunks,
            "retrieval_ms": round((time.perf_counter() - t0) * 1000, 1),
            "total_indexed_chunks": idx.get("total_chunks", len(fallback_chunks)),
        }

    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    chunks: list[dict[str, Any]] = []
    for i, doc_text in enumerate(docs):
        meta = metas[i] if i < len(metas) and metas[i] else {}
        dist = float(dists[i]) if i < len(dists) else 1.0
        similarity = max(0.0, min(1.0, round(1.0 - dist, 3)))
        chunks.append(
            {
                "rank": i + 1,
                "text": doc_text,
                "title": meta.get("title", "LangChain Documentation"),
                "section": meta.get("section", "Overview"),
                "html_url": meta.get("html_url", "https://docs.langchain.com"),
                "topic": meta.get("topic", "rag_core"),
                "similarity": similarity,
            }
        )

    return {
        "chunks": chunks,
        "retrieval_ms": round((time.perf_counter() - t0) * 1000, 1),
        "total_indexed_chunks": total_count,
    }


def _strip_markdown_for_speech(md_text: str) -> str:
    """Convert Markdown lesson output into natural spoken narration for the AI Avatar TTS."""
    # Replace fenced code blocks with a natural spoken cue
    spoken = re.sub(
        r"```[\w]*\n[\s\S]*?```",
        " Take a look at the Python code example on the board. ",
        md_text,
    )
    # Convert markdown links [label](url) -> label
    spoken = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", spoken)
    # Remove headings, bold/italic markers, inline code backticks, bullet markers
    spoken = re.sub(r"^#{1,6}\s+", "", spoken, flags=re.MULTILINE)
    spoken = re.sub(r"[*_`>~]", "", spoken)
    spoken = re.sub(r"^\s*[-+•]\s+", "", spoken, flags=re.MULTILINE)
    spoken = re.sub(r"^\s*\d+\.\s+", "", spoken, flags=re.MULTILINE)
    spoken = re.sub(r"\s+", " ", spoken).strip()
    # Keep TTS crisp and well-paced
    if len(spoken) > 1350:
        cut = spoken[:1350]
        last_period = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        if last_period > 600:
            spoken = cut[: last_period + 1]
        else:
            spoken = cut + "..."
    return spoken


def _extract_code_blocks(chunks: list[dict[str, Any]], limit: int = 1) -> list[str]:
    """Pull up to `limit` clean Python/code snippets from retrieved chunks."""
    snippets: list[str] = []
    for c in chunks:
        for match in re.findall(r"```(?:python|py)?\n([\s\S]*?)```", c["text"]):
            code = match.strip()
            if 25 <= len(code) <= 950 and code not in snippets:
                snippets.append(code)
                if len(snippets) >= limit:
                    return snippets
    return snippets


def _score_sentence(sentence: str, query_terms: set[str]) -> float:
    words = set(re.findall(r"[a-z0-9_]+", sentence.lower()))
    if not words:
        return 0.0
    overlap = len(words & query_terms)
    length_bonus = 0.4 if 45 <= len(sentence) <= 260 else 0.0
    return overlap + length_bonus


def _synthesize_local_tutor(
    question: str,
    chunks: list[dict[str, Any]],
    lesson: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Build a structured, pedagogical response + spoken script directly from retrieved chunks without an external LLM key."""
    if not chunks:
        msg = (
            "I don't have any scraped LangChain documentation in my vector database yet! "
            "Click **Scrape LangChain Docs** in the Knowledge Base tab so I can index the latest LangChain RAG guides and teach you from them."
        )
        return msg, _strip_markdown_for_speech(msg)

    query_terms = set(re.findall(r"[a-z0-9_]+", (question + " " + (lesson["title"] if lesson else "")).lower()))
    stopwords = {"what", "how", "why", "is", "are", "the", "a", "an", "in", "of", "to", "for", "and", "with", "about", "me", "teach", "explain"}
    query_terms -= stopwords

    # Collect clean prose sentences from retrieved chunks
    candidate_points: list[tuple[float, str, dict[str, Any]]] = []
    seen_norm: set[str] = set()

    for c in chunks:
        prose = re.sub(r"```[\s\S]*?```", "", c["text"])
        prose = re.sub(r"^\[[^\]]+\]\n", "", prose)
        prose = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", prose)
        prose = re.sub(r"^#{1,6}\s+.*$", "", prose, flags=re.MULTILINE)
        prose = re.sub(r"[*_`>]", "", prose)
        for raw_line in prose.splitlines():
            line = re.sub(r"^\s*[-*•\d.]+\s*", "", raw_line).strip()
            if len(line) < 40:
                continue
            for sent in re.split(r"(?<=[.!?])\s+", line):
                s = sent.strip()
                if len(s) < 40 or len(s) > 320:
                    continue
                if re.match(r"^(To build|See |For more|Click |Note:|Tip:|Warning:)", s, re.IGNORECASE):
                    continue
                norm = s[:60].lower()
                if norm in seen_norm:
                    continue
                seen_norm.add(norm)
                rank_boost = max(0.0, (6 - c["rank"]) * 0.35)
                score = _score_sentence(s, query_terms) + rank_boost
                candidate_points.append((score, s, c))

    candidate_points.sort(key=lambda x: x[0], reverse=True)
    top_points = candidate_points[:6]

    code_snippets = _extract_code_blocks(chunks, limit=1)
    top_titles = []
    for c in chunks:
        if c["title"] not in top_titles:
            top_titles.append(c["title"])

    if lesson:
        heading = f"### Lesson {lesson['step']}: {lesson['title']}"
        intro = (
            f"Welcome to **{lesson['title']}**! Based on the LangChain documentation "
            f"(*{', '.join(top_titles[:2])}*), here is how this piece of a RAG system works:"
        )
    else:
        heading = "### Dev's RAG Explanation"
        intro = (
            f"Great question! I searched the scraped LangChain docs "
            f"(*{', '.join(top_titles[:2])}*) and pulled the key concepts for you:"
        )

    bullets: list[str] = []
    core_lead = top_points[0][1] if top_points else chunks[0]["text"][:260]
    for _, sent, chunk in top_points[1:5]:
        bullets.append(f"- {sent} *([{chunk['section']}]({chunk['html_url']}))*")

    parts = [heading, intro, f"**Core Idea:** {core_lead}"]
    if bullets:
        parts.append("**Key Details from LangChain Docs:**\n" + "\n".join(bullets))

    if code_snippets:
        parts.append(f"**LangChain Pattern:**\n```python\n{code_snippets[0]}\n```")

    if lesson and lesson.get("key_takeaways"):
        takeaways = "\n".join(f"- {t}" for t in lesson["key_takeaways"])
        parts.append(f"**Lesson Checklist:**\n{takeaways}")

    parts.append(
        "*Tip: Add a free Gemini API key or connect Ollama in **Settings** for full conversational tutoring and custom code walkthroughs.*"
    )

    answer_md = "\n\n".join(parts)

    # Spoken version tailored for natural avatar speech
    spoken_parts = []
    if lesson:
        spoken_parts.append(f"Welcome to lesson {lesson['step']}: {lesson['title']}.")
    else:
        spoken_parts.append("Great question! Here is what LangChain's documentation teaches about that.")
    spoken_parts.append(core_lead)
    for _, sent, _ in top_points[1:4]:
        spoken_parts.append(sent)
    if code_snippets:
        spoken_parts.append("I have also placed a Python code example on your screen so you can see the exact LangChain pattern.")
    spoken_parts.append("Feel free to ask a follow-up question or click Quiz Me whenever you are ready!")

    speech_text = _strip_markdown_for_speech(" ".join(spoken_parts))
    return answer_md, speech_text


def _format_context_for_llm(chunks: list[dict[str, Any]]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(
            f"[Source {c['rank']}] Title: {c['title']} | Section: {c['section']} | URL: {c['html_url']}\n{c['text']}"
        )
    return "\n\n---\n\n".join(blocks)


_GENAI_CLIENTS: dict[str, Any] = {}


def _get_genai_client(api_key: str):
    from google import genai
    from google.genai import types

    if api_key not in _GENAI_CLIENTS:
        hc = httpx.Client(
            transport=httpx.HTTPTransport(local_address="0.0.0.0"),
            timeout=25.0,
        )
        _GENAI_CLIENTS[api_key] = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(httpx_client=hc),
        )
    return _GENAI_CLIENTS[api_key]


def _call_gemini(prompt: str, api_key: str, model: str = DEFAULT_GEMINI_MODEL) -> str:
    from google.genai import types

    client = _get_genai_client(api_key)
    candidates: list[str] = []
    chosen = (model or DEFAULT_GEMINI_MODEL).strip()
    if chosen and chosen != "gemini-2.5-flash":
        candidates.append(chosen)
    for fb in GEMINI_FALLBACK_MODELS:
        if fb not in candidates:
            candidates.append(fb)

    last_exc: Exception | None = None
    for candidate_model in candidates:
        try:
            cfg_kwargs: dict[str, Any] = {
                "system_instruction": AVATAR_SYSTEM_PROMPT,
                "temperature": 0.35,
                "max_output_tokens": 1100,
            }
            if candidate_model == "gemini-3.5-flash":
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            response = client.models.generate_content(
                model=candidate_model,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            return (response.text or "").strip()
        except Exception as exc:
            last_exc = exc
            if "404" in str(exc) or "NOT_FOUND" in str(exc):
                continue
            raise
    if last_exc:
        raise last_exc
    return ""


def _call_openai_compatible(
    prompt: str,
    api_key: str,
    base_url: str = "https://api.openai.com/v1",
    model: str = "gpt-4o-mini",
) -> str:
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model or "gpt-4o-mini",
        "temperature": 0.35,
        "messages": [
            {"role": "system", "content": AVATAR_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=45)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def _call_ollama(prompt: str, base_url: str = "http://localhost:11434", model: str = "llama3.2") -> str:
    endpoint = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model or "llama3.2",
        "stream": False,
        "messages": [
            {"role": "system", "content": AVATAR_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    resp = requests.post(endpoint, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    return data["message"]["content"].strip()


def resolve_llm_config(settings: dict[str, Any] | None = None) -> dict[str, str]:
    """Determine which LLM provider to use from UI settings or .env variables."""
    s = settings or {}
    preferred = (s.get("provider") or "auto").lower()

    gemini_key = (s.get("gemini_api_key") or os.getenv("GEMINI_API_KEY") or "").strip()
    openai_key = (s.get("openai_api_key") or os.getenv("OPENAI_API_KEY") or "").strip()
    openai_base = (s.get("openai_base_url") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip()
    openai_model = (s.get("openai_model") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
    raw_gemini_model = (s.get("gemini_model") or "").strip()
    gemini_model = (
        DEFAULT_GEMINI_MODEL
        if (not raw_gemini_model or raw_gemini_model == "gemini-2.5-flash")
        else raw_gemini_model
    )
    ollama_url = (s.get("ollama_base_url") or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").strip()
    ollama_model = (s.get("ollama_model") or os.getenv("OLLAMA_MODEL") or "llama3.2").strip()

    if preferred == "local_tutor":
        return {"provider": "local_tutor"}
    if preferred == "gemini" and gemini_key:
        return {"provider": "gemini", "api_key": gemini_key, "model": gemini_model}
    if preferred == "openai" and openai_key:
        return {"provider": "openai", "api_key": openai_key, "base_url": openai_base, "model": openai_model}
    if preferred == "ollama":
        return {"provider": "ollama", "base_url": ollama_url, "model": ollama_model}

    # Auto-detect
    if gemini_key:
        return {"provider": "gemini", "api_key": gemini_key, "model": gemini_model}
    if openai_key:
        return {"provider": "openai", "api_key": openai_key, "base_url": openai_base, "model": openai_model}
    return {"provider": "local_tutor"}


def suggest_followups(question: str, chunks: list[dict[str, Any]]) -> list[str]:
    """Generate contextual follow-up prompts for the learner."""
    topics = {c.get("topic", "") for c in chunks}
    suggestions = []
    if "chunking" in topics:
        suggestions.append("How do I choose chunk_size and chunk_overlap?")
    if "optimization" in topics:
        suggestions.append("When should I use MMR vs reranking?")
    if "agentic_rag" in topics:
        suggestions.append("How does LangGraph grade retrieved documents?")
    if not suggestions:
        suggestions.extend(
            [
                "Show me how RecursiveCharacterTextSplitter works in LangChain",
                "How does Agentic RAG differ from 2-step RAG?",
                "How do I improve RAG retrieval quality?",
            ]
        )
    return suggestions[:3]


def teach_with_rag(
    question: str,
    settings: dict[str, Any] | None = None,
    topic: str | None = None,
    lesson: dict[str, Any] | None = None,
    history: list[dict[str, str]] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run full RAG pipeline: retrieve LangChain chunks + synthesize Aria's spoken & visual lesson."""
    retrieval = retrieve_context(question, top_k=top_k, topic=topic)
    chunks = retrieval["chunks"]
    cfg = resolve_llm_config(settings)

    t_gen0 = time.perf_counter()
    provider_used = cfg["provider"]
    fallback_note = None

    if not chunks:
        answer_md, speech_text = _synthesize_local_tutor(question, chunks, lesson=lesson)
        provider_used = "local_tutor"
    elif cfg["provider"] == "local_tutor":
        answer_md, speech_text = _synthesize_local_tutor(question, chunks, lesson=lesson)
    else:
        history_txt = ""
        if history:
            recent = history[-4:]
            history_txt = "\n".join(f"{m.get('role', 'user').title()}: {m.get('content', '')[:300]}" for m in recent)

        lesson_instruction = ""
        if lesson:
            lesson_instruction = (
                f"You are teaching Lesson {lesson['step']}: '{lesson['title']}'. "
                f"Cover these key points naturally: {', '.join(lesson['key_takeaways'])}.\n"
            )

        prompt = (
            f"{lesson_instruction}"
            f"{'Recent conversation:\n' + history_txt + '\n\n' if history_txt else ''}"
            f"Student request: {question}\n\n"
            f"Scraped LangChain documentation context:\n{_format_context_for_llm(chunks)}\n\n"
            "Teach the student clearly using Markdown and cite the LangChain sources inline."
        )

        try:
            if cfg["provider"] == "gemini":
                answer_md = _call_gemini(prompt, cfg["api_key"], cfg["model"])
            elif cfg["provider"] == "openai":
                answer_md = _call_openai_compatible(prompt, cfg["api_key"], cfg["base_url"], cfg["model"])
            elif cfg["provider"] == "ollama":
                answer_md = _call_ollama(prompt, cfg["base_url"], cfg["model"])
            else:
                raise ValueError("Unsupported provider")
            speech_text = _strip_markdown_for_speech(answer_md)
        except Exception as exc:
            fallback_note = f"LLM provider ({cfg['provider']}) failed ({exc}); used built-in Local RAG Tutor."
            answer_md, speech_text = _synthesize_local_tutor(question, chunks, lesson=lesson)
            provider_used = "local_tutor"

    gen_ms = round((time.perf_counter() - t_gen0) * 1000, 1)

    return {
        "answer_markdown": answer_md,
        "speech_text": speech_text,
        "sources": chunks,
        "provider_used": provider_used,
        "fallback_note": fallback_note,
        "followups": suggest_followups(question, chunks),
        "pipeline_stats": {
            "retrieval_ms": retrieval["retrieval_ms"],
            "generation_ms": gen_ms,
            "chunks_retrieved": len(chunks),
            "total_indexed_chunks": retrieval["total_indexed_chunks"],
        },
    }


BUILTIN_QUIZ_BANK = [
    {
        "id": "q1",
        "topic": "chunking",
        "question": "Why does chunk size and overlap matter when splitting documents for a LangChain RAG pipeline?",
        "options": [
            "Small chunks mix too many topics, while overlap removes the need for a vector store",
            "Chunk boundaries determine what the retriever returns; mixing topics dilutes embeddings while overlap preserves context across boundaries",
            "Overlap doubles the LLM context window automatically",
            "Chunking is only required for PDFs and never for web pages",
        ],
        "correct_index": 1,
        "query": "Chunk boundaries dilute embedding split one idea chunk_overlap RecursiveCharacterTextSplitter",
    },
    {
        "id": "q2",
        "topic": "optimization",
        "question": "What problem does Maximal Marginal Relevance (MMR) solve during RAG retrieval?",
        "options": [
            "It translates user queries into SQL automatically",
            "It balances relevance to the query with diversity among retrieved chunks to avoid redundant results",
            "It replaces embedding models with regex matching",
            "It permanently deletes duplicate documents from ChromaDB",
        ],
        "correct_index": 1,
        "query": "maximal marginal relevance MMR diversity redundancy retrieval quality",
    },
    {
        "id": "q3",
        "topic": "agentic_rag",
        "question": "How does Agentic RAG (e.g., with LangGraph) differ from basic 2-step RAG?",
        "options": [
            "An agent decides when to call the retriever tool, can grade document relevance, and can rewrite queries in a loop",
            "Agentic RAG skips embeddings and passes the entire website into every prompt",
            "2-step RAG uses multiple agents while Agentic RAG forbids tool calling",
            "Agentic RAG cannot cite source URLs",
        ],
        "correct_index": 0,
        "query": "Agentic RAG LangGraph decides when to search vector store grade documents rewrite question",
    },
    {
        "id": "q4",
        "topic": "rag_core",
        "question": "What are the two core properties stored on a LangChain Document object?",
        "options": [
            "prompt and completion",
            "page_content and metadata",
            "vector_id and temperature",
            "chunks and weights",
        ],
        "correct_index": 1,
        "query": "Document page_content metadata LangChain",
    },
]


def get_quiz_question(quiz_index: int = 0) -> dict[str, Any]:
    """Return a RAG quiz question without triggering an eager embedding query on page load."""
    item = BUILTIN_QUIZ_BANK[quiz_index % len(BUILTIN_QUIZ_BANK)]
    return {
        "id": item["id"],
        "index": quiz_index % len(BUILTIN_QUIZ_BANK),
        "total": len(BUILTIN_QUIZ_BANK),
        "question": item["question"],
        "options": item["options"],
        "speech_text": f"Quiz time! {item['question']}",
        "sources": [],
    }


def grade_quiz_answer(quiz_id: str, selected_index: int, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Check the learner's quiz choice and explain why using scraped LangChain docs."""
    item = next((q for q in BUILTIN_QUIZ_BANK if q["id"] == quiz_id), BUILTIN_QUIZ_BANK[0])
    is_correct = int(selected_index) == item["correct_index"]
    correct_text = item["options"][item["correct_index"]]

    rag_res = teach_with_rag(
        question=f"Explain concisely why '{correct_text}' is the answer to: {item['question']}",
        settings=settings,
        topic=item["topic"],
        top_k=3,
    )
    prefix = "Spot on! That is completely right. " if is_correct else f"Not quite! The correct answer is: {correct_text}. "
    return {
        "correct": is_correct,
        "correct_index": item["correct_index"],
        "correct_option": correct_text,
        "explanation_markdown": f"**{'Correct!' if is_correct else 'Almost!'}** {rag_res['answer_markdown']}",
        "speech_text": prefix + rag_res["speech_text"],
        "sources": rag_res["sources"],
    }


def get_system_overview() -> dict[str, Any]:
    """Return current knowledge base stats, curriculum, and configured LLM availability."""
    index_data = load_scraped_index()
    chunk_count = index_data.get("total_chunks", 0)
    if chunk_count == 0:
        try:
            with _CHROMA_LOCK:
                chunk_count = get_chroma_collection().count()
        except Exception:
            chunk_count = 0
    return {
        "total_pages": index_data.get("total_pages", 0),
        "total_chunks": chunk_count,
        "updated_at": index_data.get("updated_at"),
        "pages": index_data.get("pages", []),
        "curriculum": CURRICULUM,
        "env_providers": {
            "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
            "openai_configured": bool(os.getenv("OPENAI_API_KEY")),
        },
    }
