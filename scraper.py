"""LangChain documentation scraper and ChromaDB indexer for the RAG Teacher app."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlparse

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import chromadb
import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"
DATA_DIR = BASE_DIR / "data"
PAGES_INDEX_PATH = DATA_DIR / "scraped_pages.json"
COLLECTION_NAME = "langchain_rag_docs"

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36"
    ),
    "Accept": "text/html,text/markdown,text/plain;q=0.9,*/*;q=0.8",
}

LLMS_PYTHON_INDEX = "https://docs.langchain.com/_llms/agent-runtime/build/python.txt"

CURATED_RAG_URLS = [
    "https://docs.langchain.com/oss/python/deepagents/rag",
    "https://docs.langchain.com/oss/python/deepagents/retrieval",
    "https://docs.langchain.com/oss/python/langchain/knowledge-base",
    "https://docs.langchain.com/oss/python/langchain/chunking",
    "https://docs.langchain.com/oss/python/langchain/retrieval-optimization",
    "https://docs.langchain.com/oss/python/langchain/multi-agent/router-knowledge-base",
    "https://docs.langchain.com/oss/python/langgraph/agentic-rag",
    "https://docs.langchain.com/oss/python/integrations/retrievers/index",
    "https://docs.langchain.com/oss/python/integrations/splitters/index",
    "https://docs.langchain.com/oss/python/integrations/embeddings/index",
    "https://docs.langchain.com/oss/python/integrations/vectorstores/index",
    "https://docs.langchain.com/oss/python/integrations/document_loaders/index",
    "https://docs.langchain.com/langsmith/evaluate-rag-tutorial",
]

RAG_KEYWORDS = (
    "rag",
    "retriev",
    "vector",
    "embed",
    "split",
    "chunk",
    "document_loader",
    "knowledge-base",
    "knowledge_base",
)


@dataclass
class ScrapedPage:
    url: str
    html_url: str
    title: str
    topic: str
    char_count: int
    chunk_count: int
    scrape_method: str
    scraped_at: str
    summary: str


def normalize_html_url(url: str) -> str:
    """Return canonical browsable URL without .md suffix or trailing slash."""
    clean = url.strip().split("#")[0].split("?")[0]
    if clean.endswith(".md"):
        clean = clean[:-3]
    if clean.endswith("/index"):
        clean = clean[:-6]
    return clean.rstrip("/")


def infer_topic(url: str, title: str) -> str:
    """Categorize a LangChain page into a curriculum topic."""
    combined = f"{url} {title}".lower()
    if "chunk" in combined or "split" in combined:
        return "chunking"
    if "embed" in combined:
        return "embeddings"
    if "vector" in combined:
        return "vectorstores"
    if "document_loader" in combined or "loader" in combined:
        return "loaders"
    if "optimization" in combined or "rerank" in combined or "hybrid" in combined:
        return "optimization"
    if "agentic" in combined or "langgraph" in combined or "router" in combined:
        return "agentic_rag"
    if "evaluat" in combined or "langsmith" in combined:
        return "evaluation"
    if "knowledge-base" in combined or "semantic search" in combined:
        return "semantic_search"
    return "rag_core"


def discover_langchain_rag_urls(extra_urls: list[str] | None = None) -> list[str]:
    """Discover LangChain RAG doc URLs from the official llms index + curated seeds."""
    seen_html: set[str] = set()
    discovered: list[str] = []

    def add_url(candidate: str) -> None:
        if not candidate or not candidate.startswith("http"):
            return
        html_u = normalize_html_url(candidate)
        if html_u in seen_html:
            return
        seen_html.add(html_u)
        discovered.append(candidate.strip())

    for seed in CURATED_RAG_URLS:
        add_url(seed)

    if extra_urls:
        for u in extra_urls:
            add_url(u)

    try:
        resp = requests.get(LLMS_PYTHON_INDEX, headers=REQUEST_HEADERS, timeout=15)
        if resp.ok:
            for match in re.findall(r"\((https://docs\.langchain\.com/[^\s\)]+)\)", resp.text):
                lower = match.lower()
                if any(k in lower for k in RAG_KEYWORDS):
                    add_url(match)
    except requests.RequestException:
        pass

    return discovered


def _clean_markdown_text(raw_md: str) -> tuple[str, str]:
    """Strip Mintlify frontmatter & boilerplate index banner, returning (title, clean_md)."""
    text = raw_md.replace("\r\n", "\n")

    # Strip leading YAML frontmatter block
    if text.startswith("---\n"):
        end_idx = text.find("\n---\n", 4)
        if end_idx != -1:
            text = text[end_idx + 5 :]

    # Strip Mintlify Documentation Index callout
    text = re.sub(
        r"^>\s*##\s*Documentation Index[\s\S]*?(?=\n#\s|\Z)",
        "",
        text.strip(),
        count=1,
    ).strip()

    # Clean Mintlify/MDX JSX wrapper tags while keeping inner content
    text = re.sub(r"</?(?:Note|Tip|Warning|Info|Tabs|Tab|Steps|Step|Accordion|Card|CardGroup)[^>]*>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    title = "LangChain Documentation"
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            break

    return title, text


def _extract_from_html(html: str, page_url: str) -> tuple[str, str, list[str]]:
    """Parse a LangChain documentation HTML page with BeautifulSoup into clean markdown-like text."""
    soup = BeautifulSoup(html, "html.parser")

    # Collect internal links for optional crawling
    found_links: list[str] = []
    parsed_base = urlparse(page_url)
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith("#"):
            continue
        abs_url = urljoin(page_url, href)
        parsed = urlparse(abs_url)
        if parsed.netloc in {"docs.langchain.com", "python.langchain.com"}:
            if any(k in abs_url.lower() for k in RAG_KEYWORDS):
                found_links.append(normalize_html_url(abs_url))

    title = ""
    h1 = soup.find("h1")
    if h1:
        title = h1.get_text(" ", strip=True)
    elif soup.title and soup.title.string:
        title = soup.title.string.split(" - ")[0].strip()

    main = soup.find("main") or soup.find("article") or soup.body
    if not main:
        return title or "LangChain Documentation", "", found_links

    for tag in main.find_all(["nav", "header", "footer", "script", "style", "aside", "button"]):
        tag.decompose()

    blocks: list[str] = []
    for elem in main.find_all(["h1", "h2", "h3", "h4", "p", "pre", "li"]):
        # Avoid double-counting nested paragraphs inside list items
        if elem.name == "p" and elem.parent and elem.parent.name == "li":
            continue
        if elem.name in {"h1", "h2", "h3", "h4"}:
            level = int(elem.name[1])
            heading_txt = elem.get_text(" ", strip=True)
            if heading_txt:
                blocks.append(f"{'#' * level} {heading_txt}")
        elif elem.name == "pre":
            code = elem.get_text("\n", strip=False).strip()
            if code:
                blocks.append(f"```python\n{code}\n```")
        elif elem.name == "li":
            li_txt = elem.get_text(" ", strip=True)
            if li_txt:
                blocks.append(f"- {li_txt}")
        else:
            p_txt = elem.get_text(" ", strip=True)
            if p_txt:
                blocks.append(p_txt)

    clean_text = "\n\n".join(blocks)
    return title or "LangChain Documentation", clean_text, found_links


def fetch_langchain_page(url: str) -> tuple[str, str, str, str, list[str]]:
    """Fetch a LangChain page, preferring clean markdown when hosted on docs.langchain.com and falling back to HTML."""
    html_url = normalize_html_url(url)
    md_candidate = url if url.endswith(".md") else f"{html_url}.md"

    # Try clean markdown endpoint first on docs.langchain.com
    if "docs.langchain.com" in md_candidate:
        try:
            resp = requests.get(md_candidate, headers=REQUEST_HEADERS, timeout=20)
            content_type = resp.headers.get("Content-Type", "").lower()
            if resp.ok and ("markdown" in content_type or "text/plain" in content_type or resp.text.lstrip().startswith(("---", "#"))):
                title, clean_md = _clean_markdown_text(resp.text)
                if len(clean_md) > 150:
                    return html_url, title, clean_md, "markdown", []
        except requests.RequestException:
            pass

    # Fallback / general web HTML scrape via BeautifulSoup
    resp = requests.get(html_url, headers=REQUEST_HEADERS, timeout=20, allow_redirects=True)
    resp.raise_for_status()
    final_html_url = normalize_html_url(resp.url)
    title, clean_text, discovered_links = _extract_from_html(resp.text, resp.url)
    return final_html_url, title, clean_text, "html_bs4", discovered_links


def split_with_sections(text: str, chunk_size: int = 1000, chunk_overlap: int = 180) -> list[dict[str, str]]:
    """Split markdown/text into chunks while preserving the nearest section heading."""
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    current_heading = "Overview"
    buffer: list[str] = []

    for line in lines:
        heading_match = re.match(r"^(#{1,3})\s+(.+)$", line.strip())
        if heading_match:
            if buffer:
                sections.append((current_heading, "\n".join(buffer).strip()))
                buffer = []
            current_heading = heading_match.group(2).strip()
        buffer.append(line)

    if buffer:
        sections.append((current_heading, "\n".join(buffer).strip()))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n```", "\n\n", "\n", ". ", " "],
    )

    chunks: list[dict[str, str]] = []
    for section_title, section_body in sections:
        if len(section_body) < 40:
            continue
        for piece in splitter.split_text(section_body):
            cleaned = piece.strip()
            if len(cleaned) >= 40:
                chunks.append({"section": section_title, "text": cleaned})
    return chunks


_CHROMA_LOCK = threading.RLock()
_CHROMA_CLIENT: chromadb.PersistentClient | None = None
_CHROMA_COLLECTION: chromadb.Collection | None = None
CHUNKS_CACHE_PATH = DATA_DIR / "chunks_cache.json"


def get_chroma_client() -> chromadb.PersistentClient:
    """Return a singleton persistent ChromaDB client."""
    global _CHROMA_CLIENT
    with _CHROMA_LOCK:
        if _CHROMA_CLIENT is None:
            CHROMA_DIR.mkdir(parents=True, exist_ok=True)
            _CHROMA_CLIENT = chromadb.PersistentClient(path=str(CHROMA_DIR))
        return _CHROMA_CLIENT


def get_chroma_collection(force_refresh: bool = False) -> chromadb.Collection:
    """Return singleton ChromaDB collection using built-in ONNX all-MiniLM-L6-v2 embeddings."""
    global _CHROMA_COLLECTION
    with _CHROMA_LOCK:
        client = get_chroma_client()
        if force_refresh or _CHROMA_COLLECTION is None:
            _CHROMA_COLLECTION = client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return _CHROMA_COLLECTION


def save_chunks_cache(collection: chromadb.Collection) -> None:
    """Persist lightweight JSON mirror of indexed chunks for low-memory lexical fallback."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw = collection.get(include=["documents", "metadatas"])
    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or []
    items = []
    for i, doc in enumerate(docs):
        meta = metas[i] if i < len(metas) and metas[i] else {}
        items.append({"text": doc, "meta": meta})
    CHUNKS_CACHE_PATH.write_text(json.dumps(items), encoding="utf-8")


def scrape_and_index(
    urls: list[str] | None = None,
    reset_collection: bool = False,
    crawl_discovered_links: bool = False,
    max_pages: int = 20,
    progress_cb: Callable[[dict], None] | None = None,
) -> dict:
    """Scrape LangChain docs from the web, chunk them, and store embeddings in ChromaDB."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    target_urls = discover_langchain_rag_urls(urls)[:max_pages]

    with _CHROMA_LOCK:
        client = get_chroma_client()
        if reset_collection:
            try:
                client.delete_collection(COLLECTION_NAME)
            except Exception:
                pass
        collection = get_chroma_collection(force_refresh=True)

    existing_pages: dict[str, dict] = {}
    if not reset_collection and PAGES_INDEX_PATH.exists():
        try:
            loaded = json.loads(PAGES_INDEX_PATH.read_text(encoding="utf-8"))
            for p in loaded.get("pages", []):
                existing_pages[p["html_url"]] = p
        except Exception:
            existing_pages = {}

    scraped_pages: list[ScrapedPage] = []
    errors: list[dict[str, str]] = []
    visited_html: set[str] = set()
    queue = list(target_urls)
    total_chunks_added = 0

    idx = 0
    while queue and len(scraped_pages) < max_pages:
        raw_url = queue.pop(0)
        norm = normalize_html_url(raw_url)
        if norm in visited_html:
            continue
        visited_html.add(norm)
        idx += 1

        if progress_cb:
            progress_cb(
                {
                    "status": "scraping",
                    "current": idx,
                    "total": min(max_pages, idx + len(queue)),
                    "current_url": raw_url,
                    "pages_done": len(scraped_pages),
                    "chunks_indexed": total_chunks_added,
                }
            )

        try:
            html_url, title, clean_text, method, discovered_links = fetch_langchain_page(raw_url)
            visited_html.add(html_url)

            if crawl_discovered_links:
                for link in discovered_links:
                    if link not in visited_html and link not in queue:
                        queue.append(link)

            if len(clean_text.strip()) < 100:
                errors.append({"url": raw_url, "error": "Page content too short"})
                continue

            topic = infer_topic(html_url, title)
            chunks = split_with_sections(clean_text)
            if not chunks:
                errors.append({"url": raw_url, "error": "No valid chunks produced"})
                continue

            # Replace previous chunks for this specific URL to avoid stale duplicates
            try:
                collection.delete(where={"html_url": html_url})
            except Exception:
                pass

            ids: list[str] = []
            documents: list[str] = []
            metadatas: list[dict] = []
            url_hash = hashlib.sha1(html_url.encode("utf-8")).hexdigest()[:12]

            for chunk_idx, chunk in enumerate(chunks):
                chunk_id = f"{url_hash}_{chunk_idx}"
                ids.append(chunk_id)
                enriched_doc = (
                    chunk["text"]
                    if chunk["text"].lstrip().startswith("#")
                    else f"[{title} — {chunk['section']}]\n{chunk['text']}"
                )
                documents.append(enriched_doc)
                metadatas.append(
                    {
                        "url": raw_url,
                        "html_url": html_url,
                        "title": title,
                        "section": chunk["section"],
                        "topic": topic,
                        "chunk_index": chunk_idx,
                        "scrape_method": method,
                    }
                )

            collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
            total_chunks_added += len(chunks)

            # Build short plain summary
            plain_preview = re.sub(r"```[\s\S]*?```", "", clean_text)
            plain_preview = re.sub(r"[#>*`\[\]]", "", plain_preview)
            plain_preview = re.sub(r"\s+", " ", plain_preview).strip()[:220]

            page_record = ScrapedPage(
                url=raw_url,
                html_url=html_url,
                title=title,
                topic=topic,
                char_count=len(clean_text),
                chunk_count=len(chunks),
                scrape_method=method,
                scraped_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                summary=plain_preview,
            )
            scraped_pages.append(page_record)
            existing_pages[html_url] = asdict(page_record)

        except Exception as exc:
            errors.append({"url": raw_url, "error": str(exc)})

    merged_pages = list(existing_pages.values())
    merged_pages.sort(key=lambda p: p.get("title", ""))

    index_payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_pages": len(merged_pages),
        "total_chunks": collection.count(),
        "pages": merged_pages,
        "last_errors": errors,
    }
    PAGES_INDEX_PATH.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    try:
        save_chunks_cache(collection)
    except Exception:
        pass

    result = {
        "status": "completed",
        "pages_scraped": len(scraped_pages),
        "chunks_indexed": total_chunks_added,
        "total_collection_chunks": collection.count(),
        "total_pages": len(merged_pages),
        "errors": errors,
    }
    if progress_cb:
        progress_cb(result)
    return result


def load_scraped_index() -> dict:
    """Load saved scraped pages metadata, or empty structure if none yet."""
    if PAGES_INDEX_PATH.exists():
        try:
            return json.loads(PAGES_INDEX_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"updated_at": None, "total_pages": 0, "total_chunks": 0, "pages": [], "last_errors": []}


if __name__ == "__main__":
    print("Scraping LangChain RAG documentation...")
    res = scrape_and_index(
        reset_collection=True,
        max_pages=20,
        progress_cb=lambda info: print(
            f"[{info.get('status')}] {info.get('current', '')}/{info.get('total', '')} {info.get('current_url', '')}"
        ),
    )
    print("Done:", json.dumps(res, indent=2))
