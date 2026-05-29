#!/usr/bin/env python3
"""Minimal browser UI backend for the GraphRAG Agent.

- Serves `web/index.html`.
- Provides a streaming `/api/chat` endpoint using Server-Sent Events over fetch().
- Sends a GraphRAG entity/relationship snapshot for the user query and for
  GraphRAG tool queries when possible.
"""
from __future__ import annotations

import argparse
import base64
import cgi
import json
import mimetypes
import os
import re
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
import urllib.request

# Avoid proxy-related httpx/socks issues inherited from shell environments.
for _v in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_v, None)

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
UPLOAD_DIR = WEB_DIR / "uploads"
OUTPUT_DIR = WEB_DIR / "outputs"
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
SOURCE_FILE_ROOTS = [Path(p).resolve() for p in os.environ.get("SOURCE_FILE_ROOTS", "/data/share/user7/04-PDFs").split(":") if p]
TEXT_PREVIEW_EXTS = {".md", ".txt", ".mmd", ".csv", ".json", ".yaml", ".yml", ".log", ".py", ".sh"}
_FILE_INDEX_CACHE: dict[str, Any] = {"built_at": 0.0, "items": [], "by_id": {}}
sys.path.insert(0, str(ROOT))

import agent_chat  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402


AGENT = None
PROFILE = "qwen35vllm"
GRAPH_CACHE: dict[str, dict[str, Any]] = {}
MAX_GRAPH_CACHE = 128


def _keyword_text_unit_search_in_frames(frames: dict[str, Any], query: str, limit: int) -> list[Any]:
    terms = [t.lower() for t in re.findall(r"[A-Za-z0-9_\-]{2,}|[\u4e00-\u9fff]{2,}", query or "")]
    rows: list[tuple[float, Any]] = []
    for _, row in frames["text_units"].iterrows():
        text = str(row.get("text", ""))
        lower = text.lower()
        score = sum(lower.count(t) for t in terms)
        if score:
            rows.append((float(score), row))
    rows.sort(key=lambda x: x[0], reverse=True)
    if not rows:
        return [r for _, r in frames["text_units"].head(limit).iterrows()]
    return [r for _, r in rows[:limit]]


def _vector_text_unit_search_for(output_dir: Path, frames: dict[str, Any], query: str, limit: int) -> list[Any]:
    try:
        import lancedb
        vector = agent_chat._embed_query(query)
        db = lancedb.connect(str(output_dir / "lancedb"))
        table = db.open_table("default-text_unit-text")
        hits = table.search(vector).limit(limit).to_pandas()
        if "id" not in hits.columns:
            return _keyword_text_unit_search_in_frames(frames, query, limit)
        text_units = frames["text_units"]
        out = []
        for hid in hits["id"]:
            m = text_units[text_units["id"] == hid]
            if not m.empty:
                out.append(m.iloc[0])
        return out or _keyword_text_unit_search_in_frames(frames, query, limit)
    except Exception:
        return _keyword_text_unit_search_in_frames(frames, query, limit)


def _json_default(obj: Any) -> Any:
    try:
        if hasattr(obj, "item"):
            return obj.item()
    except Exception:
        pass
    return str(obj)


def _shorten(text: Any, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "..."


def _format_bytes(n: int) -> str:
    value = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{n} B"


def _as_float(value: Any, default: float = 1.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _add_node(nodes: dict[str, dict[str, Any]], node_id: str, label: str, group: str, **extra: Any) -> None:
    node_id = str(node_id or "").strip()
    if not node_id:
        return
    if node_id not in nodes:
        nodes[node_id] = {"id": node_id, "label": str(label or node_id), "group": group, **extra}
    else:
        nodes[node_id].update({k: v for k, v in extra.items() if v not in (None, "")})


def _overlaps(value: Any, wanted: set[str]) -> bool:
    try:
        return bool(set(map(str, agent_chat._as_list(value))) & wanted)
    except Exception:
        return False


def build_graph_snapshot(query: str, limit_texts: int = 16, limit_entities: int = 32, limit_edges: int = 48, corpus: str = "default") -> dict[str, Any]:
    """Build a compact graph snapshot from GraphRAG parquet/LanceDB for UI display."""
    query = re.sub(r"\s+", " ", str(query or "")).strip()
    if not query:
        return {"query": query, "nodes": [], "edges": [], "sources": [], "stats": {}, "corpus": corpus}
    corpus = "04pdfs" if corpus == "04pdfs" else "default"
    key = f"{corpus}:{query.lower()}"
    if key in GRAPH_CACHE:
        return GRAPH_CACHE[key]

    t0 = time.time()
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    citation_entities: list[dict[str, Any]] = []
    citation_relationships: list[dict[str, Any]] = []

    if corpus == "04pdfs":
        frames = agent_chat._load_04pdfs_graph_frames()
        output_dir = agent_chat.GRAPHRAG_04PDFS_OUTPUT
    else:
        frames = agent_chat._load_graph_frames()
        output_dir = agent_chat.GRAPHRAG_OUTPUT
    docs = frames["documents"]
    entities = frames["entities"]
    relationships = frames["relationships"]
    text_hits = _vector_text_unit_search_for(output_dir, frames, query, limit=limit_texts)
    hit_ids = {str(r.get("id")) for r in text_hits if r is not None}

    for i, r in enumerate(text_hits):
        doc_titles = []
        for did in agent_chat._as_list(r.get("document_ids"))[:4]:
            try:
                matched = docs[docs["id"] == did]
                if not matched.empty:
                    doc_titles.append(str(matched.iloc[0].get("title", did)))
            except Exception:
                doc_titles.append(str(did))
        sources.append(
            {
                "sid": f"S{i}",
                "id": str(r.get("id")),
                "rank": i,
                "documents": doc_titles,
                "text": _shorten(r.get("text", ""), 1600),
            }
        )

    if hit_ids:
        ent_hits = entities[entities["text_unit_ids"].apply(lambda v: _overlaps(v, hit_ids))].copy()
        rel_hits = relationships[relationships["text_unit_ids"].apply(lambda v: _overlaps(v, hit_ids))].copy()
    else:
        ent_hits = entities.head(0).copy()
        rel_hits = relationships.head(0).copy()

    if not ent_hits.empty:
        sort_cols = [c for c in ("degree", "frequency") if c in ent_hits.columns]
        if sort_cols:
            ent_hits = ent_hits.sort_values(sort_cols, ascending=False).head(limit_entities)
        else:
            ent_hits = ent_hits.head(limit_entities)

    entity_names: set[str] = set()
    for _, e in ent_hits.iterrows():
        title = str(e.get("title", "")).strip()
        if not title:
            continue
        entity_names.add(title)
        degree = _as_float(e.get("degree"), 1.0)
        eid = f"E{e.get('human_readable_id')}" if str(e.get("human_readable_id", "")).strip() else ""
        desc = _shorten(e.get("description", ""), 700)
        citation_entities.append(
            {
                "eid": eid,
                "title": title,
                "type": str(e.get("type", "entity") or "entity"),
                "degree": degree,
                "frequency": _as_float(e.get("frequency"), 0.0),
                "description": desc,
            }
        )
        _add_node(
            nodes,
            title,
            title,
            "entity",
            eid=eid,
            type=str(e.get("type", "entity") or "entity"),
            degree=degree,
            description=_shorten(e.get("description", ""), 260),
        )

    if not rel_hits.empty:
        sort_cols = [c for c in ("weight", "combined_degree") if c in rel_hits.columns]
        if sort_cols:
            rel_hits = rel_hits.sort_values(sort_cols, ascending=False)
        # Prefer edges between retrieved entities, but keep fallback if the entity list is sparse.
        filtered = rel_hits[
            rel_hits.apply(
                lambda r: str(r.get("source", "")) in entity_names or str(r.get("target", "")) in entity_names,
                axis=1,
            )
        ]
        if not filtered.empty:
            rel_hits = filtered
        rel_hits = rel_hits.head(limit_edges)

    seen_edges: set[tuple[str, str, str]] = set()
    for _, rel in rel_hits.iterrows():
        source = str(rel.get("source", "")).strip()
        target = str(rel.get("target", "")).strip()
        if not source or not target:
            continue
        _add_node(nodes, source, source, "entity")
        _add_node(nodes, target, target, "entity")
        human_id = str(rel.get("human_readable_id", "")).strip()
        rid = f"R{human_id}" if human_id else f"{source}->{target}"
        edge_key = (source, target, rid)
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)
        desc = _shorten(rel.get("description", ""), 900)
        citation_relationships.append(
            {
                "rid": rid,
                "source": source,
                "target": target,
                "description": desc,
                "weight": _as_float(rel.get("weight"), 1.0),
            }
        )
        edges.append(
            {
                "id": rid,
                "source": source,
                "target": target,
                "label": _shorten(rel.get("description", ""), 90),
                "weight": _as_float(rel.get("weight"), 1.0),
            }
        )

    graph = {
        "query": query,
        "nodes": list(nodes.values()),
        "edges": edges,
        "sources": sources,
        "entities": citation_entities,
        "relationships": citation_relationships,
        "corpus": corpus,
        "stats": {
            "nodes": len(nodes),
            "edges": len(edges),
            "sources": len(sources),
            "elapsed": round(time.time() - t0, 3),
        },
    }
    if len(GRAPH_CACHE) >= MAX_GRAPH_CACHE:
        GRAPH_CACHE.pop(next(iter(GRAPH_CACHE)))
    GRAPH_CACHE[key] = graph
    return graph


def setup_agent(profile: str) -> None:
    global AGENT, PROFILE
    PROFILE = profile
    agent_chat.ACTIVE_PROFILE = profile
    agent_chat.SHOW_REASONING = False
    # The CLI renderer prints model streaming chunks to terminal. Disable it for web mode.
    agent_chat._print_reasoning_chunk = lambda text: None  # type: ignore[attr-defined]
    agent_chat._print_answer_chunk = lambda text: None  # type: ignore[attr-defined]
    agent_chat._close_reasoning_block = lambda: None  # type: ignore[attr-defined]

    print(f"[web] profile={profile}; checking services...", flush=True)
    print(f"[web] {agent_chat._ensure_services()}", flush=True)
    AGENT, _ = agent_chat.build_agent()
    print("[web] agent ready", flush=True)


def _clean_answer(content: Any) -> str:
    text = str(content or "").strip()
    try:
        _reasoning, final = agent_chat._split_content_reasoning(text)
        return (final or text).strip()
    except Exception:
        return text


def _safe_static_path(prefix: str, request_path: str) -> Path | None:
    base = UPLOAD_DIR if prefix == "/uploads/" else OUTPUT_DIR
    rel = request_path[len(prefix):]
    target = (base / rel).resolve()
    try:
        target.relative_to(base.resolve())
    except ValueError:
        return None
    return target if target.is_file() else None


def _is_under_source_roots(path: Path) -> bool:
    try:
        resolved = path.resolve()
        return any(resolved.is_relative_to(root) for root in SOURCE_FILE_ROOTS)
    except Exception:
        return False


def _build_file_index(refresh: bool = False) -> list[dict[str, Any]]:
    if _FILE_INDEX_CACHE["items"] and not refresh:
        return _FILE_INDEX_CACHE["items"]
    items: list[dict[str, Any]] = []
    by_id: dict[str, Path] = {}
    for root in SOURCE_FILE_ROOTS:
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            try:
                st = p.stat()
                rel = str(p.relative_to(root))
                fid = uuid.uuid5(uuid.NAMESPACE_URL, str(p.resolve())).hex
                item = {
                    "id": fid,
                    "root": str(root),
                    "name": p.name,
                    "stem": p.stem,
                    "ext": p.suffix.lower() or "[no_ext]",
                    "path": str(p.resolve()),
                    "relative_path": rel,
                    "size": st.st_size,
                    "size_human": _format_bytes(st.st_size),
                    "mtime": st.st_mtime,
                }
                items.append(item)
                by_id[fid] = p.resolve()
            except Exception:
                continue
    _FILE_INDEX_CACHE.update({"built_at": time.time(), "items": items, "by_id": by_id})
    return items


def _file_search_terms(query: str) -> list[str]:
    terms = re.findall(r"[A-Za-z0-9_\-\.]{2,}|[\u4e00-\u9fff]{2,}", query or "")
    if not terms and query.strip():
        terms = [query.strip()]
    return [t.lower() for t in terms]


def search_source_files(query: str, limit: int = 100, refresh: bool = False) -> dict[str, Any]:
    query = re.sub(r"\s+", " ", str(query or "")).strip()
    if not query:
        return {"ok": False, "error": "query is required", "results": []}
    limit = max(1, min(int(limit or 100), 500))
    q = query.lower()
    terms = _file_search_terms(query)
    rows: list[tuple[int, int, str, dict[str, Any]]] = []
    for item in _build_file_index(refresh=refresh):
        name = item["name"].lower()
        stem = item["stem"].lower()
        rel = item["relative_path"].lower()
        score = 0
        if stem == q or name == q:
            score += 200
        if q in stem:
            score += 120
        if q in name:
            score += 100
        if q in rel:
            score += 50
        for term in terms:
            if term in stem:
                score += 20
            elif term in name:
                score += 14
            if term in rel:
                score += 5
        if score > 0:
            rows.append((score, len(item["name"]), item["relative_path"], item))
    rows.sort(key=lambda x: (-x[0], x[1], x[2]))
    results = []
    for rank, (score, _name_len, _rel, item) in enumerate(rows[:limit], 1):
        result = dict(item)
        result.update({
            "rank": rank,
            "score": score,
            "view_url": f"/api/source-file?id={item['id']}",
            "download_url": f"/api/source-file?id={item['id']}&download=1",
        })
        results.append(result)
    return {
        "ok": True,
        "query": query,
        "total": len(rows),
        "returned": len(results),
        "indexed_files": len(_FILE_INDEX_CACHE.get("items") or []),
        "built_at": _FILE_INDEX_CACHE.get("built_at", 0),
        "roots": [str(r) for r in SOURCE_FILE_ROOTS],
        "results": results,
    }


def _source_file_by_id(fid: str) -> Path | None:
    if not _FILE_INDEX_CACHE["by_id"]:
        _build_file_index(refresh=False)
    path = _FILE_INDEX_CACHE["by_id"].get(fid)
    if path and path.is_file() and _is_under_source_roots(path):
        return path
    return None


def _normalize_uploaded_images(images: Any) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if not isinstance(images, list):
        return out
    for item in images[:4]:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        path = str(item.get("path") or "").strip()
        name = str(item.get("name") or Path(path or url).name or "image").strip()
        if not url.startswith("/uploads/") or not path:
            continue
        target = Path(path).resolve()
        try:
            target.relative_to(UPLOAD_DIR.resolve())
        except ValueError:
            continue
        if target.is_file() and target.suffix.lower() in ALLOWED_IMAGE_EXTS:
            out.append({"url": url, "path": str(target), "name": name, "mime": mimetypes.guess_type(str(target))[0] or "image/png"})
    return out


def _image_content_items(images: list[dict[str, str]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for img in images:
        path = Path(img["path"])
        mime = img.get("mime") or mimetypes.guess_type(str(path))[0] or "image/png"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        items.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    return items


def _format_image_context(images: list[dict[str, str]]) -> str:
    if not images:
        return ""
    lines = ["\n[Attached images]"]
    for i, img in enumerate(images, 1):
        lines.append(f"{i}. name={img['name']} | local_path={img['path']} | public_url={img['url']}")
    return "\n".join(lines)


def analyze_images_with_qwen35(user_message: str, images: list[dict[str, str]], timeout: int = 180) -> str:
    """Stage-1 multimodal understanding: convert images into plain text for the ReAct agent."""
    if not images:
        return ""
    prof = agent_chat._profile()
    api_base = str(prof["api_base"]).rstrip("/")
    model = str(prof["model_name"])
    prompt = (
        "你是图像理解/OCR助手。请根据用户问题分析上传图片，输出可供后续文本Agent使用的纯文本摘要。\n"
        "要求：\n"
        "1. 先描述图像整体内容、布局和关键对象。\n"
        "2. 尽可能提取图片中的文字、表格、公式、图例、坐标轴、文件名或报错信息。\n"
        "3. 如果是论文截图或图表，说明可能的主题、可见标题/标签和异常之处。\n"
        "4. 不要调用工具；不要编造看不清的内容，看不清就明确说明。\n\n"
        f"用户问题：{user_message or '请描述并分析图片。'}"
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}, *_image_content_items(images)]
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 1800,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{api_base}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"},
        method="POST",
    )
    data = json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8"))
    raw = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
    return _clean_answer(raw) or str(raw or "").strip()


class Handler(BaseHTTPRequestHandler):
    server_version = "GraphRAGAgentWeb/0.1"
    protocol_version = "HTTP/1.1"

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False, default=_json_default).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path, content_type: str = "text/html; charset=utf-8", download: bool = False) -> None:
        raw = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        if download:
            safe_name = path.name.replace('"', "_")
            self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"')
        self.end_headers()
        self.wfile.write(raw)

    def _sse_start(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

    def _sse(self, event: str, data: Any) -> None:
        raw = (
            f"event: {event}\n"
            f"data: {json.dumps(data, ensure_ascii=False, default=_json_default)}\n\n"
        ).encode("utf-8")
        self.wfile.write(raw)
        self.wfile.flush()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            self._send_file(WEB_DIR / "index.html")
            return
        if parsed.path == "/api/file-title-search":
            try:
                query = (qs.get("q") or [""])[0]
                limit = int((qs.get("limit") or ["100"])[0])
                refresh = (qs.get("refresh") or ["0"])[0] == "1"
                self._send_json(search_source_files(query, limit=limit, refresh=refresh))
            except Exception as e:
                self._send_json({"ok": False, "error": f"{type(e).__name__}: {e}", "results": []}, status=500)
            return
        if parsed.path == "/api/source-file":
            fid = (qs.get("id") or [""])[0]
            target = _source_file_by_id(fid)
            if target is None:
                self.send_error(404)
                return
            download = (qs.get("download") or ["0"])[0] == "1"
            mime = mimetypes.guess_type(str(target))[0]
            if not mime:
                mime = "text/plain; charset=utf-8" if target.suffix.lower() in TEXT_PREVIEW_EXTS else "application/octet-stream"
            self._send_file(target, mime, download=download)
            return
        if parsed.path == "/api/status":
            prof = agent_chat._profile()
            chat_port = int(prof["api_base"].rstrip("/").split(":")[-1].split("/")[0])
            self._send_json(
                {
                    "ok": True,
                    "profile": PROFILE,
                    "model": prof["model_name"],
                    "chat_port": chat_port,
                    "chat_ok": agent_chat._check_port(chat_port),
                    "embedding_ok": agent_chat._check_port(8001),
                    "graphrag_chat_ok": agent_chat._check_port(agent_chat.GRAPHRAG_CHAT_PORT),
                    "query_server_ok": agent_chat._check_port(agent_chat.GRAPHRAG_QUERY_SERVER_PORT),
                }
            )
            return
        for prefix in ("/uploads/", "/outputs/"):
            if parsed.path.startswith(prefix):
                target = _safe_static_path(prefix, parsed.path)
                if target is None:
                    self.send_error(404)
                    return
                self._send_file(target, mimetypes.guess_type(str(target))[0] or "application/octet-stream")
                return
        self.send_error(404)

    def _handle_upload(self) -> None:
        ctype = self.headers.get("Content-Type", "")
        if not ctype.startswith("multipart/form-data"):
            self._send_json({"ok": False, "error": "multipart/form-data required"}, status=400)
            return
        form = cgi.FieldStorage(fp=self.rfile, headers=self.headers, environ={"REQUEST_METHOD": "POST", "CONTENT_TYPE": ctype})
        field = form["file"] if "file" in form else None
        if field is None or not getattr(field, "filename", ""):
            self._send_json({"ok": False, "error": "file field is required"}, status=400)
            return
        raw = field.file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            self._send_json({"ok": False, "error": "image too large"}, status=413)
            return
        original = Path(str(field.filename)).name
        ext = Path(original).suffix.lower() or ".png"
        if ext not in ALLOWED_IMAGE_EXTS:
            self._send_json({"ok": False, "error": f"unsupported image type: {ext}"}, status=400)
            return
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        name = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{ext}"
        target = UPLOAD_DIR / name
        target.write_bytes(raw)
        self._send_json({"ok": True, "name": original, "url": f"/uploads/{name}", "path": str(target), "mime": mimetypes.guess_type(str(target))[0] or "image/png", "size": len(raw)})

    def do_POST(self) -> None:  # noqa: N802
        parsed_path = urlparse(self.path).path
        if parsed_path == "/api/upload":
            self._handle_upload()
            return
        if parsed_path != "/api/chat":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            message = str(payload.get("message", "")).strip()
            images = _normalize_uploaded_images(payload.get("images", []))
            thread_id = str(payload.get("thread_id") or f"web-{uuid.uuid4().hex[:8]}")
            if not message and not images:
                self._send_json({"ok": False, "error": "message or image is required"}, status=400)
                return
            if not message and images:
                message = "请描述并分析我上传的图片。"
        except Exception as e:
            self._send_json({"ok": False, "error": f"bad request: {type(e).__name__}: {e}"}, status=400)
            return

        self._sse_start()
        t0 = time.time()
        last_ai_msg: AIMessage | None = None
        last_tool_query: str | None = None
        tool_seen: set[str] = set()
        context_counter = 0
        streamed_answer: list[str] = []
        streamed_thinking: list[str] = []
        old_print_reasoning = agent_chat._print_reasoning_chunk
        old_print_answer = agent_chat._print_answer_chunk
        old_close_reasoning = agent_chat._close_reasoning_block

        def send_reasoning_delta(text: str) -> None:
            if text:
                streamed_thinking.append(text)
                self._sse("thinking_delta", {"text": text})

        def send_answer_delta(text: str) -> None:
            if not text:
                return
            if not streamed_answer and not text.strip():
                return
            streamed_answer.append(text)
            self._sse("answer_delta", {"text": text})

        try:
            self._sse("status", {"text": "building GraphRAG graph snapshot", "thread_id": thread_id})
            try:
                graph = build_graph_snapshot(message)
                graph.update({"context_id": "user-query", "tool": "user_query", "tool_query": message, "citation_context": False})
                self._sse("graph", graph)
            except Exception as e:
                self._sse("warning", {"text": f"graph snapshot failed: {type(e).__name__}: {e}"})

            image_analysis = ""
            if images:
                self._sse("status", {"text": "analyzing uploaded image(s) with Qwen3.5 multimodal"})
                try:
                    image_analysis = analyze_images_with_qwen35(message, images)
                    self._sse("image_analysis", {"text": image_analysis, "images": images})
                except Exception as e:
                    image_analysis = f"[image analysis failed: {type(e).__name__}: {e}]"
                    self._sse("warning", {"text": image_analysis})

            planner_hint = agent_chat._plan_user_request(message)
            image_context = _format_image_context(images)
            web_output_instruction = (
                "\n\n[Web UI image output instruction]\n"
                "If you generate plots or images with Python, save them under "
                f"{OUTPUT_DIR} and embed them in the final answer using Markdown like "
                "![caption](/outputs/filename.png)."
            )
            image_analysis_context = f"\n\n[Image analysis]\n{image_analysis}" if image_analysis else ""
            executor_input = f"{planner_hint}\n\n[User request]\n{message}{image_context}{image_analysis_context}{web_output_instruction}"
            # Stage-2 must be pure text. Passing image_url through ReAct/tool history can
            # make Qwen3.5's tool template fail with: No user query found in messages.
            human_content: Any = executor_input
            cfg = {"configurable": {"thread_id": thread_id}}
            self._sse("status", {"text": "agent is thinking / calling tools"})

            assert AGENT is not None
            agent_chat._reset_stream_rendering()
            agent_chat._REASONING_HEADER_PRINTED = False
            agent_chat._print_reasoning_chunk = send_reasoning_delta  # type: ignore[assignment]
            agent_chat._print_answer_chunk = send_answer_delta  # type: ignore[assignment]
            agent_chat._close_reasoning_block = lambda: None  # type: ignore[assignment]

            for chunk in AGENT.stream(
                {"messages": [HumanMessage(content=human_content)]},
                config=cfg,
                stream_mode="values",
            ):
                msgs = chunk.get("messages", [])
                if not msgs:
                    continue
                last = msgs[-1]
                if isinstance(last, AIMessage):
                    if getattr(last, "tool_calls", None):
                        agent_chat._finalize_stream_rendering()
                        agent_chat._reset_stream_rendering()
                        for tc in last.tool_calls:
                            name = tc.get("name", "tool")
                            args = tc.get("args", {}) or {}
                            query = str(args.get("query", "") or "")
                            tag = f"{name}:{query}"
                            last_tool_query = query or last_tool_query
                            if tag not in tool_seen:
                                tool_seen.add(tag)
                                context_id = ""
                                if name.startswith("graphrag_") and query:
                                    context_counter += 1
                                    context_id = f"ctx-{context_counter}"
                                self._sse("tool", {"name": name, "args": args, "context_id": context_id})
                                if context_id:
                                    try:
                                        corpus = "04pdfs" if name.startswith("graphrag_04pdfs_") else "default"
                                        graph = build_graph_snapshot(query, corpus=corpus)
                                        graph.update({"context_id": context_id, "tool": name, "tool_query": query, "citation_context": True})
                                        self._sse("graph", graph)
                                    except Exception as e:
                                        self._sse("warning", {"text": f"tool graph failed: {type(e).__name__}: {e}"})
                    last_ai_msg = last
                elif isinstance(last, ToolMessage):
                    content = str(last.content or "")
                    self._sse(
                        "tool_result",
                        {
                            "name": getattr(last, "name", None) or "tool",
                            "chars": len(content),
                            "preview": _shorten(content, 800),
                            "query": last_tool_query or "",
                        },
                    )

            agent_chat._finalize_stream_rendering()
            answer = _clean_answer(last_ai_msg.content if last_ai_msg else "")
            if not streamed_answer:
                self._sse("answer", {"text": answer or "[no answer]"})
            self._sse(
                "done",
                {
                    "elapsed": round(time.time() - t0, 2),
                    "thread_id": thread_id,
                    "answer_streamed": bool(streamed_answer),
                    "thinking_streamed": bool(streamed_thinking),
                },
            )
        except Exception as e:
            self._sse("error", {"text": f"{type(e).__name__}: {e}"})
        finally:
            agent_chat._print_reasoning_chunk = old_print_reasoning  # type: ignore[assignment]
            agent_chat._print_answer_chunk = old_print_answer  # type: ignore[assignment]
            agent_chat._close_reasoning_block = old_close_reasoning  # type: ignore[assignment]

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[web] " + (fmt % args) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal Web UI for GraphRAG Agent")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model", choices=list(agent_chat.MODEL_PROFILES), default="qwen35vllm")
    args = parser.parse_args()

    if not (WEB_DIR / "index.html").exists():
        raise FileNotFoundError(WEB_DIR / "index.html")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_agent(args.model)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[web] open http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
