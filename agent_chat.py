"""
GraphRAG LangChain Agent (subprocess CLI 版)
============================================

用 LangChain 1.x + langgraph 的 create_react_agent 实现一个带短期记忆的对话 Agent。
两个工具内部都通过 subprocess 调用 `graphrag query` CLI，零侵入复用现有 GraphRAG 索引。

LLM    : Qwen3-32B-AWQ      via http://127.0.0.1:8888/v1
存储   : /home/user7/graphrag_md/output (parquet + lancedb)
记忆   : InMemorySaver (进程内, 按 thread_id 隔离)

CLI 命令:
    python agent_chat.py
对话内命令:
    :quit | :q | exit | quit     退出
    :clear                       开新会话 (重置 thread_id)
    :status                      查看服务/索引状态
    :tools                       列工具
    :history                     打印当前会话消息列表
"""

from __future__ import annotations

import os
# === 极重要：在导入任何 LangChain 之前清除代理变量，否则 httpx 会因 socks 依赖崩溃 ===
for _v in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
           "ALL_PROXY", "all_proxy"):
    os.environ.pop(_v, None)

import os
import sys
import re
import time
import uuid
import json
import shutil
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage, BaseMessage
from langchain_core.messages.utils import trim_messages, count_tokens_approximately
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import InMemorySaver

# 通用工具（shell / 文件读写 / python_eval 等）
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_tools import GENERIC_TOOLS  # noqa: E402
from web_tools import WEB_TOOLS  # noqa: E402


# =====================================================================
# 1. 常量
# =====================================================================
GRAPHRAG_ROOT = Path("/home/user7/graphrag_md")
GRAPHRAG_BIN = "/home/user7/miniconda3/envs/graphrag/bin/graphrag"
START_SVC = GRAPHRAG_ROOT / "start_services.sh"           # 旧服务（chat:8888 + embedding:8001）
START_SVC_QWEN35 = GRAPHRAG_ROOT / "start_services_qwen35.sh"  # Qwen3.5 transformers 服务（:8889）
START_SVC_QWEN35_VLLM = GRAPHRAG_ROOT / "start_services_qwen35_vllm.sh"  # Qwen3.5 vLLM 服务（:8894）
START_GRAPHRAG_SVC = GRAPHRAG_ROOT / "start_graphrag_services.sh"  # GraphRAG 专用 chat + 常驻 query server

# 两套 chat 模型 profile，由 --model CLI 参数切换
MODEL_PROFILES = {
    "qwen3": {  # 默认：Qwen3-32B-AWQ on 8888
        "label":         "Qwen3-32B-AWQ",
        "api_base":      "http://127.0.0.1:8888/v1",
        "model_name":    "/home/user7/models/qwen/Qwen3-32B-AWQ",
        "start_script":  str(START_SVC),
        "ports_required": [8888, 8001],   # 这套需要 chat 和 embedding 都在
    },
    "qwen35": {  # Qwen3.5-27B transformers + bitsandbytes on 8889
        "label":         "Qwen3.5-27B (transformers-8bit)",
        "api_base":      "http://127.0.0.1:8889/v1",
        "model_name":    "qwen3.5-27b",
        "start_script":  str(START_SVC_QWEN35),
        "ports_required": [8889, 8001],
    },
    "qwen35vllm": {  # Qwen3.5-27B vLLM 0.19.1, TP=4, max_model_len=262144 on 8894
        "label":         "Qwen3.5-27B (vLLM TP4 262K)",
        "api_base":      "http://127.0.0.1:8894/v1",
        "model_name":    "qwen3.5-27b-vllm019-tp4",
        "start_script":  str(START_SVC_QWEN35_VLLM),
        "ports_required": [8894, 8001],
        "content_reasoning": True,
    },
}
ACTIVE_PROFILE = "qwen3"  # 由 main() 根据 CLI flag 修改

def _profile() -> dict:
    return MODEL_PROFILES[ACTIVE_PROFILE]
CHAT_API_BASE = MODEL_PROFILES[ACTIVE_PROFILE]["api_base"]   # 兼容旧引用，main() 里会重新赋值
CHAT_MODEL = MODEL_PROFILES[ACTIVE_PROFILE]["model_name"]    # 同上

# Agent 行为参数
MAX_HISTORY_TOKENS = 7000  # 进 LLM 前最多保留的历史消息 token 数（vLLM 已扩到 32K，留足空间）
QUERY_TIMEOUT_SEC = 300     # 单次 graphrag query 最长等待，避免失败请求长时间卡住
GRAPHRAG_QUERY_CONFIG = GRAPHRAG_ROOT / "settings_query_fast.yaml"
WATER_ACOUSTICS_KB_ROOT = Path(os.environ.get("WATER_ACOUSTICS_KB_ROOT", "/data/share/user7/graphrag_04pdfs_10perdir"))
GRAPHRAG_OUTPUT = Path(os.environ.get("GRAPHRAG_OUTPUT", str(WATER_ACOUSTICS_KB_ROOT / "output")))
QUERY_RESPONSE_TYPE = "Detailed answer with citations"
EMBEDDING_API_BASE = "http://127.0.0.1:8001/v1"
EMBEDDING_MODEL = "qwen/Qwen3-Embedding-8B"
GRAPHRAG_CHAT_PORT = int(os.environ.get("GRAPHRAG_CHAT_PORT", "8891"))
GRAPHRAG_QUERY_SERVER_PORT = int(os.environ.get("GRAPHRAG_QUERY_PORT", "8899"))
GRAPHRAG_QUERY_SERVER = os.environ.get("GRAPHRAG_QUERY_SERVER", f"http://127.0.0.1:{GRAPHRAG_QUERY_SERVER_PORT}/query")
GRAPHRAG_QUERY_MODE = os.environ.get("GRAPHRAG_QUERY_MODE", "deep")  # fast | deep
GRAPHRAG_METHOD_TIMEOUTS = {"basic": 120, "local": 260, "global": 360}


# =====================================================================
# 2. 通用工具函数
# =====================================================================
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run_cmd(args: list[str], timeout: int = QUERY_TIMEOUT_SEC) -> tuple[int, str, str]:
    """同步跑一条命令；返回 (returncode, stdout, stderr)。"""
    env = os.environ.copy()
    for v in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
              "ALL_PROXY", "all_proxy"):
        env.pop(v, None)
    try:
        p = subprocess.run(
            args,
            cwd=str(GRAPHRAG_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        return 124, e.stdout or "", f"TIMEOUT after {timeout}s"
    except Exception as e:
        return 1, "", f"EXEC_ERROR: {e}"


def _check_port(port: int) -> bool:
    rc, out, _ = run_cmd(["bash", "-c", f"ss -ltn 'sport = :{port}' | grep -q ':{port}'"], timeout=5)
    return rc == 0


def _ensure_services() -> str:
    """确保 Agent 主服务、embedding，以及 GraphRAG 专用查询栈就绪。"""
    p = _profile()
    chat_port = int(p["api_base"].rstrip("/").split(":")[-1].split("/")[0])
    embed_port = 8001

    started_msg = []

    # 1) Agent 主 chat 服务
    if not _check_port(chat_port):
        script = p["start_script"]
        print(f"[agent] chat port {chat_port} not listening; starting via {script} ...")
        run_cmd(["bash", script, "start"], timeout=120)
        started_msg.append(f"chat:{chat_port}")

    # 2) embedding 服务（GraphRAG 与 graph-lite 共用）。qwen35vllm 占用 GPU0-3，避免误启动 8888 chat。
    if not _check_port(embed_port):
        print(f"[agent] embedding port {embed_port} not listening; starting embedding via {START_SVC} ...")
        if ACTIVE_PROFILE == "qwen35vllm":
            run_cmd(["bash", "-c", f"EMBED_GPU=6 bash {START_SVC} start-embedding"], timeout=180)
        else:
            run_cmd(["bash", str(START_SVC), "start"], timeout=120)
        started_msg.append(f"embedding:{embed_port}")

    # 3) GraphRAG 专用 chat + 常驻 query server。qwen35vllm 占 GPU0-3 时，GraphRAG chat 改用 GPU4-5 TP2。
    if not _check_port(GRAPHRAG_CHAT_PORT) or not _check_port(GRAPHRAG_QUERY_SERVER_PORT):
        print(
            f"[agent] GraphRAG query stack not ready "
            f"(chat:{GRAPHRAG_CHAT_PORT}, server:{GRAPHRAG_QUERY_SERVER_PORT}); "
            f"starting via {START_GRAPHRAG_SVC} ..."
        )
        if ACTIVE_PROFILE == "qwen35vllm":
            rc, out, err = run_cmd(["bash", "-c", f"GRAPHRAG_CHAT_GPU=4,5 GRAPHRAG_CHAT_TP=2 bash {START_GRAPHRAG_SVC} start"], timeout=900)
        else:
            rc, out, err = run_cmd(["bash", str(START_GRAPHRAG_SVC), "start"], timeout=900)
        if rc == 0:
            started_msg.append(f"graphrag:{GRAPHRAG_CHAT_PORT}/{GRAPHRAG_QUERY_SERVER_PORT}")
        else:
            print(f"[agent] GraphRAG query stack start failed rc={rc}: {(err or out).strip()[:800]}")

    # 4) 等待主 chat + embedding 就绪；GraphRAG 查询栈单独展示状态。
    for _ in range(90):
        if _check_port(chat_port) and _check_port(embed_port):
            gchat = "✓" if _check_port(GRAPHRAG_CHAT_PORT) else "✗"
            gserver = "✓" if _check_port(GRAPHRAG_QUERY_SERVER_PORT) else "✗"
            tag = "(just started: " + ",".join(started_msg) + ")" if started_msg else ""
            return (
                f"chat:{chat_port} ✓  embedding:{embed_port} ✓  "
                f"graphrag-chat:{GRAPHRAG_CHAT_PORT} {gchat}  "
                f"query-server:{GRAPHRAG_QUERY_SERVER_PORT} {gserver} {tag}"
            ).strip()
        time.sleep(5)
    raise RuntimeError(
        f"vLLM 服务在 7.5 分钟内仍未就绪 (chat:{chat_port}, embedding:{embed_port})，"
        f"请检查 runtime_logs/。当前 profile = {ACTIVE_PROFILE}"
    )


# =====================================================================
# 3. GraphRAG 工具：subprocess 调 CLI
# =====================================================================

# graphrag query 的输出尾部经常带一行 "SUCCESS: ..."，我们去掉它
_GRAPHRAG_NOISE_RE = re.compile(r"^\s*SUCCESS:.*$", re.MULTILINE)


def _strip_query_noise(text: str) -> str:
    text = strip_ansi(text)
    text = _GRAPHRAG_NOISE_RE.sub("", text)
    # 去掉开头大段空行
    return text.strip()


_QUERY_CACHE: dict[tuple[str, str, str], str] = {}
_QUERY_CACHE_04PDFS: dict[tuple[str, str, str], str] = {}
_QUERY_CACHE_MAX = 128


def _query_cache_key(method: str, query: str, mode: str) -> tuple[str, str, str]:
    normalized = re.sub(r"\s+", " ", query.strip().lower())
    return method.strip().lower(), mode.strip().lower(), normalized


def _query_server_request_to(server_url: str, method: str, query: str, mode: str, timeout: int) -> str:
    payload = json.dumps({"method": method, "query": query, "mode": mode}).encode("utf-8")
    req = urllib.request.Request(
        server_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not data.get("ok"):
        raise RuntimeError(data.get("error") or "resident query server returned ok=false")
    return str(data.get("answer") or "").strip()


def _query_server_request(method: str, query: str, mode: str, timeout: int) -> str:
    return _query_server_request_to(GRAPHRAG_QUERY_SERVER, method, query, mode, timeout)


def _run_graphrag_query_cli(method: str, query: str, timeout: int) -> str:
    """GraphRAG CLI fallback；使用 fast/deep YAML 指向专用 8891 chat 服务。"""
    args = [
        GRAPHRAG_BIN, "query",
        "--root", str(GRAPHRAG_ROOT),
        "--data", str(GRAPHRAG_OUTPUT),
        "--method", method,
        "--query", query,
        "--response-type", QUERY_RESPONSE_TYPE,
    ]
    if GRAPHRAG_QUERY_CONFIG.exists():
        args.extend(["--config", str(GRAPHRAG_QUERY_CONFIG)])

    rc, out, err = run_cmd(args, timeout=timeout)
    if rc != 0:
        detail = (err or out).strip()
        return f"[graphrag {method}_search FAILED rc={rc}] {detail[:1200]}"
    return _strip_query_noise(out) or f"[graphrag {method}_search returned empty]"


def _run_graphrag_query(method: str, query: str) -> str:
    """优先走常驻 Query Server；失败时 fallback 到 GraphRAG CLI。"""
    method = method.strip().lower()
    query = query.strip()
    mode = "fast" if method == "basic" else GRAPHRAG_QUERY_MODE
    timeout = GRAPHRAG_METHOD_TIMEOUTS.get(method, QUERY_TIMEOUT_SEC)
    cache_key = _query_cache_key(method, query, mode)
    if cache_key in _QUERY_CACHE:
        return _QUERY_CACHE[cache_key]

    body = ""
    if os.environ.get("GRAPHRAG_QUERY_SERVER_DISABLE", "0") != "1":
        try:
            body = _query_server_request(method, query, mode, timeout=timeout)
        except Exception as e:
            body = f"[resident graphrag {method}_search unavailable: {type(e).__name__}: {e}]\n"

    if not body or body.startswith("[resident graphrag"):
        fallback = _run_graphrag_query_cli(method, query, timeout=timeout + 60)
        body = body + fallback if body else fallback

    if len(_QUERY_CACHE) >= _QUERY_CACHE_MAX:
        _QUERY_CACHE.pop(next(iter(_QUERY_CACHE)))
    _QUERY_CACHE[cache_key] = body
    return body


def _run_graphrag_04pdfs_query(method: str, query: str) -> str:
    """Query the independent 04-PDFs 10-per-directory GraphRAG index via :8901."""
    method = method.strip().lower()
    query = query.strip()
    mode = "fast" if method == "basic" else GRAPHRAG_QUERY_MODE
    timeout = GRAPHRAG_METHOD_TIMEOUTS.get(method, QUERY_TIMEOUT_SEC)
    cache_key = _query_cache_key(method, query, mode)
    if cache_key in _QUERY_CACHE_04PDFS:
        return _QUERY_CACHE_04PDFS[cache_key]
    try:
        body = _query_server_request_to(GRAPHRAG_04PDFS_QUERY_SERVER, method, query, mode, timeout=timeout)
    except Exception as e:
        body = f"[04-PDFs resident graphrag {method}_search FAILED: {type(e).__name__}: {e}]"
    if len(_QUERY_CACHE_04PDFS) >= _QUERY_CACHE_MAX:
        _QUERY_CACHE_04PDFS.pop(next(iter(_QUERY_CACHE_04PDFS)))
    _QUERY_CACHE_04PDFS[cache_key] = body
    return body


def _load_graph_frames_for(base: Path):
    """按 output 路径加载 GraphRAG parquet；同一 agent 进程内复用。"""
    if not hasattr(_load_graph_frames_for, "cache"):
        _load_graph_frames_for.cache = {}
    cache = _load_graph_frames_for.cache
    key = str(base.resolve())
    if key not in cache:
        import pandas as pd
        cache[key] = {
            "documents": pd.read_parquet(base / "documents.parquet"),
            "text_units": pd.read_parquet(base / "text_units.parquet"),
            "entities": pd.read_parquet(base / "entities.parquet"),
            "relationships": pd.read_parquet(base / "relationships.parquet"),
        }
    return cache[key]


def _load_graph_frames():
    """按需加载默认 GraphRAG parquet；同一 agent 进程内复用。"""
    return _load_graph_frames_for(GRAPHRAG_OUTPUT)


def _load_04pdfs_graph_frames():
    """加载 04-PDFs 独立 GraphRAG parquet。"""
    return _load_graph_frames_for(GRAPHRAG_04PDFS_OUTPUT)


def _is_missing_scalar(value) -> bool:
    """Return True only for scalar missing values; never truth-test arrays."""
    if value is None:
        return True
    try:
        import pandas as pd
        missing = pd.isna(value)
        if isinstance(missing, bool):
            return missing
        if getattr(missing, "shape", ()) == ():
            return bool(missing)
    except Exception:
        pass
    return False


def _as_list(value) -> list:
    """Normalize parquet/list-like cells (numpy arrays, pyarrow scalars, NaN) to a Python list."""
    if _is_missing_scalar(value):
        return []
    if isinstance(value, str):
        return [value] if value else []
    if hasattr(value, "as_py"):
        try:
            value = value.as_py()
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            value = value.tolist()
        except Exception:
            pass
    if _is_missing_scalar(value):
        return []
    if isinstance(value, dict):
        value = value.values()
    if isinstance(value, (list, tuple, set)):
        items = []
        for item in value:
            items.extend(_as_list(item))
        return items
    return [value]


def _embed_query(query: str) -> list[float]:
    payload = json.dumps({"model": EMBEDDING_MODEL, "input": query}).encode("utf-8")
    req = urllib.request.Request(
        f"{EMBEDDING_API_BASE}/embeddings",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"][0]["embedding"]


def _keyword_text_unit_search(query: str, limit: int = 6):
    frames = _load_graph_frames()
    terms = [t.lower() for t in re.findall(r"[\w\u4e00-\u9fff]{2,}", query)]
    rows = []
    for _, row in frames["text_units"].iterrows():
        text = str(row.get("text", ""))
        lower = text.lower()
        score = sum(lower.count(t) for t in terms)
        if score:
            rows.append((score, row))
    rows.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in rows[:limit]]


def _vector_text_unit_search(query: str, limit: int = 6):
    try:
        import lancedb
        vector = _embed_query(query)
        db = lancedb.connect(str(GRAPHRAG_OUTPUT / "lancedb"))
        table = db.open_table("default-text_unit-text")
        hits = table.search(vector).limit(limit).to_pandas()
        frames = _load_graph_frames()
        text_units = frames["text_units"]
        if "id" not in hits.columns:
            return []
        return [text_units[text_units["id"] == hid].iloc[0] for hid in hits["id"] if not text_units[text_units["id"] == hid].empty]
    except Exception:
        return _keyword_text_unit_search(query, limit=limit)


def _shorten(text: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "..."


def _clean_doc_line(line: str) -> str:
    line = re.sub(r"\s+", " ", str(line)).strip()
    return re.sub(r"^#+\s*", "", line).strip()


_TITLE_WORDS = {
    "speech", "audio", "acoustic", "acoustics", "noise", "control", "algorithm",
    "algorithms", "array", "arrays", "beamformer", "beamformers", "microphone",
    "signal", "signals", "enhancement", "separation", "localization", "estimation",
    "detection", "filter", "filtering", "adaptive", "network", "networks", "system",
    "systems", "sensor", "sensors", "design", "analysis", "model", "models",
}


def _is_noise_doc_line(line: str) -> bool:
    lower = line.lower()
    return (
        not line
        or re.match(r"^(page\s+\d+|\d+)$", lower) is not None
        or "transactions" in lower
        or "transact" in lower
        or "proceedings" in lower
        or "vol." in lower
        or "copyright" in lower
        or "doi:" in lower
        or "@" in line
        or line.startswith("![]")
        or line.startswith("<")
    )


def _has_title_word(line: str) -> bool:
    return bool({w.lower() for w in re.findall(r"[A-Za-z]+", line)} & _TITLE_WORDS)


def _looks_like_author_line(line: str, next_line: str = "") -> bool:
    lower = line.lower()
    next_lower = next_line.lower()
    if "member, ieee" in lower or "student member" in lower or "senior member" in lower:
        return True
    if re.search(r"\[\d+\]", line) and not _has_title_word(line):
        return True
    if "," in line and re.search(r"\b[A-Z][a-zA-Z.\-]+\b", line) and not _has_title_word(line):
        return True
    nameish = re.match(r"^(and\s+)?[A-Z][A-Za-z.\-]+(?:\s+(and\s+)?[A-Z][A-Za-z.\-]+){1,5}$", line)
    if nameish and not _has_title_word(line):
        return bool(
            next_lower.startswith("abstract")
            or next_line.startswith(",")
            or "member" in next_lower
            or re.match(r"^and\s+[A-Z][A-Za-z.\-]+", next_line)
        )
    return False


def _infer_document_title(row) -> str:
    """Infer human-readable paper title from markdown text; fallback to indexed filename."""
    indexed = str(row.get("title", "")).strip()
    fallback = indexed[:-3] if indexed.endswith(".md") else indexed
    text = str(row.get("text", "") or "")
    raw_lines = [_clean_doc_line(l) for l in text.splitlines()]
    lines = [l for l in raw_lines if not _is_noise_doc_line(l)]

    # Prefer explicit markdown heading for non-DOI filenames. DOI OCR files often
    # split the title across multiple lines after generic "Page 1" headings.
    if not indexed.startswith("10_"):
        for raw in raw_lines[:80]:
            if raw and not _is_noise_doc_line(raw) and not raw.lower().startswith("page "):
                return raw

    if not lines:
        return fallback

    abs_idx = next((i for i, l in enumerate(lines) if l.lower().startswith("abstract")), min(len(lines), 25))
    candidates = lines[:abs_idx]
    title_lines: list[str] = []
    for i, line in enumerate(candidates[:20]):
        next_line = candidates[i + 1] if i + 1 < len(candidates) else ""
        if title_lines and _looks_like_author_line(line, next_line):
            break
        if len(line) <= 2:
            continue
        if not title_lines and _looks_like_author_line(line, next_line):
            continue
        title_lines.append(line)
        if len(" ".join(title_lines)) >= 220:
            break

    inferred = " ".join(title_lines).strip()
    return inferred or fallback


@tool
def graphrag_list_documents() -> str:
    """List ALL indexed documents/papers directly from GraphRAG documents.parquet.

    Use this tool, not semantic search, whenever the user asks for all papers,
    all document titles, indexed files, corpus inventory, or knowledge-base
    document list.
    """
    try:
        docs = _load_graph_frames()["documents"]
        lines = [f"GraphRAG indexed documents: {len(docs)} total", ""]
        for i, (_, row) in enumerate(docs.iterrows(), 1):
            indexed = str(row.get("title", "")).strip()
            inferred = _infer_document_title(row)
            if indexed and inferred and inferred != indexed and inferred != indexed.removesuffix(".md"):
                lines.append(f"{i}. {inferred}  (indexed file: {indexed})")
            else:
                lines.append(f"{i}. {inferred or indexed}")
        return "\n".join(lines)
    except Exception as e:
        return f"[graphrag_list_documents FAILED: {type(e).__name__}: {e}]"


def _doc_terms(query: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z0-9_\-]{2,}|[\u4e00-\u9fff]{2,}", query or "")]


def _score_document(row: Any, query: str, inferred_title: str) -> int:
    indexed = str(row.get("title", ""))
    text_head = str(row.get("text", ""))[:3000]
    haystack = f"{inferred_title}\n{indexed}\n{text_head}".lower()
    terms = _doc_terms(query)
    if not terms:
        return 0
    return sum(haystack.count(t) for t in terms)


def _find_document_rows_in_frames(frames: dict, query: str, limit: int = 8) -> list[tuple[int, int, Any, str]]:
    docs = frames["documents"]
    rows: list[tuple[int, int, Any, str]] = []
    for pos, (_, row) in enumerate(docs.iterrows(), 1):
        inferred = _infer_document_title(row)
        score = _score_document(row, query, inferred)
        indexed = str(row.get("title", "")).lower()
        if query.strip().lower() in indexed or query.strip().lower() in inferred.lower():
            score += 20
        if score > 0:
            rows.append((score, pos, row, inferred))
    rows.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    return rows[:limit]


def _find_document_rows(query: str, limit: int = 8) -> list[tuple[int, int, Any, str]]:
    return _find_document_rows_in_frames(_load_graph_frames(), query, limit=limit)


def _find_04pdfs_document_rows(query: str, limit: int = 8) -> list[tuple[int, int, Any, str]]:
    return _find_document_rows_in_frames(_load_04pdfs_graph_frames(), query, limit=limit)


def _infer_document_year(row: Any) -> str:
    indexed = str(row.get("title", ""))
    text = str(row.get("text", ""))[:3000]
    for src in (indexed, text):
        m = re.search(r"\b(19\d{2}|20\d{2})\b", src)
        if m:
            return m.group(1)
    return "unknown"


def _infer_document_authors(row: Any) -> str:
    text = str(row.get("text", "") or "")
    indexed = str(row.get("title", ""))
    raw_lines = [_clean_doc_line(l) for l in text.splitlines()]

    # Chinese markdown usually has: # title / authors / （affiliation） / 摘要
    if not indexed.startswith("10_"):
        compact = [l for l in raw_lines[:20] if l and not l.lower().startswith("page ")]
        title = _infer_document_title(row)
        for i, line in enumerate(compact):
            if line == title or title in line:
                authors = []
                for nxt in compact[i + 1:i + 5]:
                    if re.search(r"^(摘要|关键词|Abstract)[:：]", nxt, re.I) or re.search(r"^[（(].*[）)]$", nxt):
                        break
                    if nxt and not _is_noise_doc_line(nxt):
                        authors.append(nxt)
                if authors:
                    return _shorten(" ".join(authors).strip(" ，,"), 220)

    lines = [l for l in raw_lines if l and not _is_noise_doc_line(l)]
    abs_idx = next((i for i, l in enumerate(lines) if l.lower().startswith("abstract")), min(len(lines), 25))
    title = _infer_document_title(row)
    title_words = set(_doc_terms(title))
    candidates = lines[:abs_idx]
    author_lines = []
    seen_title = False
    for line in candidates[:25]:
        line_words = set(_doc_terms(line))
        if line == title or (title_words and len(title_words & line_words) >= min(3, len(title_words))):
            seen_title = True
            continue
        if seen_title or _looks_like_author_line(line):
            if not _has_title_word(line) or "member" in line.lower() or "," in line:
                author_lines.append(line)
        if len(author_lines) >= 4:
            break
    authors = " ".join(author_lines).strip(" ,")
    return authors or "unknown"


def _extract_document_abstract(row: Any, max_chars: int = 900) -> str:
    text = re.sub(r"\s+", " ", str(row.get("text", "") or "")).strip()
    m = re.search(r"Abstract[—\-: ]+(.*?)(?:\bIndex Terms\b|\bI\.\s*INTRODUCTION\b|\bIntroduction\b|<--- Page Split --->)", text, re.IGNORECASE)
    if not m:
        return "unknown"
    return _shorten(m.group(1), max_chars)


def _infer_document_affiliations(row: Any) -> str:
    """Best-effort affiliation extraction from OCR markdown front matter."""
    text = str(row.get("text", "") or "")
    raw_lines = [_clean_doc_line(l) for l in text.splitlines()]
    lines = [l for l in raw_lines if l and not l.startswith("![]") and not l.startswith("<")]

    # Chinese papers often put affiliations in full-width parentheses below authors.
    zh_affs = []
    for line in lines[:30]:
        if re.search(r"[（(].*(大学|学院|研究所|实验室|中心|公司|部门|单位|院).*[）)]", line):
            zh_affs.append(line.strip())
    if zh_affs:
        return _shorten("; ".join(dict.fromkeys(zh_affs)), 450)

    aff_keywords = re.compile(
        r"\b(University|College|Institute|Laboratory|Lab|Labs|Department|School|Faculty|"
        r"Center|Centre|Division|Corporation|Inc\.?|Ltd\.?|Research|Academy|Hospital|"
        r"National|Oak Ridge|MIT|IBM|Microsoft|Google|Naval|Office|Laboratoire|CNRS)\b",
        re.IGNORECASE,
    )
    stop_re = re.compile(r"^(Abstract|Index Terms|I\.\s*INTRODUCTION|Introduction)\b", re.IGNORECASE)
    affs = []
    for line in lines[:70]:
        if stop_re.search(line):
            break
        if "@" in line:
            continue
        if aff_keywords.search(line) or re.search(r"^\[\d+\]", line):
            # Avoid obvious title lines.
            if not (_has_title_word(line) and len(line.split()) > 10 and not re.search(r"University|Institute|Laboratory|Department|School|Research", line, re.I)):
                affs.append(line.strip(" ,"))
    affs = [a for a in dict.fromkeys(affs) if a]
    return _shorten("; ".join(affs), 600) if affs else "unknown"


@tool
def graphrag_document_catalog() -> str:
    """Return a compact full catalog: count, title, indexed file, authors, and affiliations for every document.

    Use this single tool when the user asks for all papers plus authors and/or
    affiliations/units. It avoids calling `graphrag_document_metadata` once per paper.
    """
    try:
        docs = _load_graph_frames()["documents"]
        lines = [
            f"GraphRAG indexed documents: {len(docs)} total",
            "Fields: #. Title | Authors | Affiliations/Units | Indexed file",
            "Note: authors and affiliations are best-effort extractions from OCR markdown; 'unknown' means not reliably found.",
            "",
        ]
        for i, (_, row) in enumerate(docs.iterrows(), 1):
            title = _infer_document_title(row)
            indexed = str(row.get("title", "")).strip()
            authors = _shorten(_infer_document_authors(row), 220)
            affiliations = _shorten(_infer_document_affiliations(row), 360)
            lines.append(f"{i}. {title} | Authors: {authors} | Affiliations/Units: {affiliations} | Indexed file: {indexed}")
        return "\n".join(lines)
    except Exception as e:
        return f"[graphrag_document_catalog FAILED: {type(e).__name__}: {e}]"


@tool
def graphrag_find_document(query: str) -> str:
    """Find whether a paper/document exists in the indexed corpus.

    Use this when the user asks if a particular paper/title/file/DOI exists.
    Returns ranked matches from documents.parquet without semantic answer synthesis.
    """
    try:
        hits = _find_document_rows(query, limit=10)
        if not hits:
            return f"[document not found] No indexed document matched: {query}"
        lines = [f"Document matches for: {query}", ""]
        for score, pos, row, inferred in hits:
            indexed = str(row.get("title", "")).strip()
            lines.append(f"{pos}. {inferred}  (indexed file: {indexed}, score={score})")
        return "\n".join(lines)
    except Exception as e:
        return f"[graphrag_find_document FAILED: {type(e).__name__}: {e}]"


@tool
def graphrag_document_metadata(query: str) -> str:
    """Return metadata for a matched paper: inferred title, indexed file, year, authors, and abstract.

    Use this when the user asks for a paper's title, authors, year, venue-like
    source, abstract, or metadata. The query may be a title, file name, DOI-like
    indexed name, or document number.
    """
    try:
        docs = _load_graph_frames()["documents"]
        q = query.strip()
        row = None
        pos = None
        if q.isdigit() and 1 <= int(q) <= len(docs):
            pos = int(q)
            row = docs.iloc[pos - 1]
        else:
            hits = _find_document_rows(q, limit=1)
            if hits:
                _, pos, row, _ = hits[0]
        if row is None or pos is None:
            return f"[document metadata not found] No indexed document matched: {query}"
        title = _infer_document_title(row)
        indexed = str(row.get("title", "")).strip()
        year = _infer_document_year(row)
        authors = _infer_document_authors(row)
        abstract = _extract_document_abstract(row)
        return "\n".join([
            f"Document #{pos}",
            f"Title: {title}",
            f"Indexed file: {indexed}",
            f"Year: {year}",
            f"Authors: {authors}",
            f"Abstract: {abstract}",
        ])
    except Exception as e:
        return f"[graphrag_document_metadata FAILED: {type(e).__name__}: {e}]"


@tool
def graphrag_graph_lite_search(query: str) -> str:
    """Fast graph-aware retrieval without running GraphRAG's full local/global LLM query.

    It retrieves relevant text units from LanceDB, then attaches linked entities
    and relationships from GraphRAG parquet. Use when you want most of local
    search's entity/relationship evidence but lower latency.
    """
    try:
        frames = _load_graph_frames()
        text_hits = _vector_text_unit_search(query, limit=6)
        if not text_hits:
            return "[graph_lite_search returned empty]"

        hit_ids = [r["id"] for r in text_hits]
        hit_id_set = set(hit_ids)
        entities = frames["entities"]
        relationships = frames["relationships"]
        docs = frames["documents"]

        def overlaps(ids):
            return bool(set(_as_list(ids)) & hit_id_set)

        ent_hits = entities[entities["text_unit_ids"].apply(overlaps)].copy()
        rel_hits = relationships[relationships["text_unit_ids"].apply(overlaps)].copy()
        if not ent_hits.empty:
            ent_hits = ent_hits.sort_values(["degree", "frequency"], ascending=False).head(12)
        if not rel_hits.empty:
            rel_hits = rel_hits.sort_values(["weight", "combined_degree"], ascending=False).head(12)

        lines = ["Graph-lite retrieval result (fast, graph-aware). Preserve citations if used.", ""]
        lines.append("[Sources]")
        for i, r in enumerate(text_hits[:6]):
            doc_titles = []
            for did in _as_list(r.get("document_ids"))[:3]:
                m = docs[docs["id"] == did]
                if not m.empty:
                    doc_titles.append(str(m.iloc[0].get("title", did)))
            title = "; ".join(doc_titles) if doc_titles else "unknown document"
            lines.append(f"S{i}: {title} | text_unit={str(r['id'])[:12]} | {_shorten(r.get('text', ''), 650)}")

        lines.append("\n[Entities]")
        if ent_hits.empty:
            lines.append("(none linked to retrieved text units)")
        else:
            for _, e in ent_hits.iterrows():
                lines.append(f"E{e.get('human_readable_id')}: {e.get('title')} ({e.get('type')}) - {_shorten(e.get('description', ''), 220)}")

        lines.append("\n[Relationships]")
        if rel_hits.empty:
            lines.append("(none linked to retrieved text units)")
        else:
            for _, rel in rel_hits.iterrows():
                lines.append(f"R{rel.get('human_readable_id')}: {rel.get('source')} -> {rel.get('target')} (w={rel.get('weight')}) - {_shorten(rel.get('description', ''), 240)}")

        lines.append("\nCitation hint: cite retrieved evidence as [Data: Sources (S0,S1); Entities (E...); Relationships (R...)]")
        return "\n".join(lines)
    except Exception as e:
        return f"[graph_lite_search FAILED: {type(e).__name__}: {e}]"


@tool
def graphrag_basic_search(query: str) -> str:
    """Fast vector search over indexed text units. Use as the default quick RAG lookup.

    This is usually much faster than GraphRAG local/global search and is suitable
    for first-pass lookup, document-title lookup, and ordinary factual questions.
    """
    return _run_graphrag_query("basic", query)


@tool
def graphrag_local_search(query: str) -> str:
    """Deep local search over the resident GraphRAG query server.

    Use for specific facts, methods, formulas, parameters, entities, and
    relationships in indexed papers when high-quality evidence synthesis is
    worth the extra latency. The server keeps parquet/LanceDB hot in memory and
    uses the dedicated GraphRAG chat service instead of the Agent chat service.
    """
    return _run_graphrag_query("local", query)


@tool
def graphrag_global_search(query: str) -> str:
    """Deep corpus-level overview over the resident GraphRAG query server.

    Use for summaries, trends, and cross-paper synthesis. The server keeps
    community reports hot in memory and uses a dedicated high-context GraphRAG
    chat service for higher quality global answers.
    """
    return _run_graphrag_query("global", query)


@tool
def graphrag_parallel_local_global_search(query: str) -> str:
    """Run local and global GraphRAG searches concurrently, then return both results.

    Use for broad-but-detailed questions that need both paper-level evidence and
    corpus-level synthesis, such as comparisons, trends with supporting details,
    or comprehensive literature analysis.
    """
    try:
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_local = ex.submit(_run_graphrag_query, "local", query)
            fut_global = ex.submit(_run_graphrag_query, "global", query)
            local = fut_local.result(timeout=GRAPHRAG_METHOD_TIMEOUTS.get("local", 260) + 30)
            global_ = fut_global.result(timeout=GRAPHRAG_METHOD_TIMEOUTS.get("global", 360) + 30)
        return "\n\n".join([
            "[Parallel GraphRAG result: LOCAL evidence]",
            local,
            "[Parallel GraphRAG result: GLOBAL synthesis]",
            global_,
        ])
    except Exception as e:
        return f"[parallel local/global FAILED: {type(e).__name__}: {e}]"


@tool
def graphrag_04pdfs_list_documents() -> str:
    """List ALL documents in the independent 04-PDFs sampled GraphRAG index.

    Use when the user asks about the newly added 04-PDFs corpus, the 1000-paper
    sampled index, expanded corpus, or documents from /home/user7/04-PDFs_markdown.
    """
    try:
        docs = _load_04pdfs_graph_frames()["documents"]
        lines = [f"04-PDFs GraphRAG indexed documents: {len(docs)} total", ""]
        for i, (_, row) in enumerate(docs.iterrows(), 1):
            indexed = str(row.get("title", "")).strip()
            inferred = _infer_document_title(row)
            if indexed and inferred and inferred != indexed and inferred != indexed.removesuffix(".md"):
                lines.append(f"{i}. {inferred}  (indexed file: {indexed})")
            else:
                lines.append(f"{i}. {inferred or indexed}")
        return "\n".join(lines)
    except Exception as e:
        return f"[graphrag_04pdfs_list_documents FAILED: {type(e).__name__}: {e}]"


@tool
def graphrag_04pdfs_find_document(query: str) -> str:
    """Find whether a paper/document exists in the 04-PDFs sampled GraphRAG index."""
    try:
        hits = _find_04pdfs_document_rows(query, limit=10)
        if not hits:
            return f"[04-PDFs document not found] No indexed document matched: {query}"
        lines = [f"04-PDFs document matches for: {query}", ""]
        for score, pos, row, inferred in hits:
            indexed = str(row.get("title", "")).strip()
            lines.append(f"{pos}. {inferred}  (indexed file: {indexed}, score={score})")
        return "\n".join(lines)
    except Exception as e:
        return f"[graphrag_04pdfs_find_document FAILED: {type(e).__name__}: {e}]"


@tool
def graphrag_04pdfs_document_metadata(query: str) -> str:
    """Return metadata for a matched paper in the 04-PDFs sampled GraphRAG index."""
    try:
        docs = _load_04pdfs_graph_frames()["documents"]
        q = query.strip()
        row = None
        pos = None
        if q.isdigit() and 1 <= int(q) <= len(docs):
            pos = int(q)
            row = docs.iloc[pos - 1]
        else:
            hits = _find_04pdfs_document_rows(q, limit=1)
            if hits:
                _, pos, row, _ = hits[0]
        if row is None or pos is None:
            return f"[04-PDFs document metadata not found] No indexed document matched: {query}"
        return "\n".join([
            f"04-PDFs Document #{pos}",
            f"Title: {_infer_document_title(row)}",
            f"Indexed file: {str(row.get('title', '')).strip()}",
            f"Year: {_infer_document_year(row)}",
            f"Authors: {_infer_document_authors(row)}",
            f"Abstract: {_extract_document_abstract(row)}",
        ])
    except Exception as e:
        return f"[graphrag_04pdfs_document_metadata FAILED: {type(e).__name__}: {e}]"


@tool
def graphrag_04pdfs_basic_search(query: str) -> str:
    """Fast vector/basic search over the independent 04-PDFs sampled index."""
    return _run_graphrag_04pdfs_query("basic", query)


@tool
def graphrag_04pdfs_local_search(query: str) -> str:
    """Deep local search over the independent 04-PDFs sampled GraphRAG index."""
    return _run_graphrag_04pdfs_query("local", query)


@tool
def graphrag_04pdfs_global_search(query: str) -> str:
    """Corpus-level global search over the independent 04-PDFs sampled GraphRAG index."""
    return _run_graphrag_04pdfs_query("global", query)


@tool
def graphrag_04pdfs_parallel_local_global_search(query: str) -> str:
    """Run 04-PDFs local and global searches concurrently, then return both results."""
    try:
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_local = ex.submit(_run_graphrag_04pdfs_query, "local", query)
            fut_global = ex.submit(_run_graphrag_04pdfs_query, "global", query)
            local = fut_local.result(timeout=GRAPHRAG_METHOD_TIMEOUTS.get("local", 260) + 30)
            global_ = fut_global.result(timeout=GRAPHRAG_METHOD_TIMEOUTS.get("global", 360) + 30)
        return "\n\n".join([
            "[04-PDFs Parallel GraphRAG result: LOCAL evidence]",
            local,
            "[04-PDFs Parallel GraphRAG result: GLOBAL synthesis]",
            global_,
        ])
    except Exception as e:
        return f"[04-PDFs parallel local/global FAILED: {type(e).__name__}: {e}]"


# =====================================================================
# 4. Agent 装配
# =====================================================================
SYSTEM_PROMPT = """你是水声工程/海洋声学科研助手，同时可处理代码、文件、环境排障等通用任务。回答一律中文；专业术语首次出现给中英对照；不得杜撰论文、作者、年份、公式、数值、路径或引用。

# 工具路由（Planner → Executor）
仅当问题需要已索引论文/知识库内容时才调用 GraphRAG；代码审查、文件修改、GPU/进程、环境排障、普通编程和闲聊不要调用 GraphRAG。需要最新/外部/官网/联网信息时使用 Web 工具，不要把 Web 结果伪装成知识库内容。

| 问题类型 | 首选工具 |
|---|---|
| “有哪些论文/标题/文档/全部文献/文档列表” | `graphrag_list_documents` |
| “某论文是否存在/有没有收录/找某标题或 DOI” | `graphrag_find_document` |
| “某论文摘要/作者/年份/元数据/第 N 篇信息” | `graphrag_document_metadata` |
| 快速事实、普通论文内容问答 | `graphrag_graph_lite_search` |
| 深度细节、方法、公式、参数、实体关系 | `graphrag_local_search` |
| 综述、趋势、跨论文主题、语料整体情况 | `graphrag_global_search` |
| 同时需要局部证据和全局综述/比较分析 | `graphrag_parallel_local_global_search` |
| 最新/当前/联网/官网/版本/release/GitHub/arXiv/DOI 外部核验 | `web_search_and_read` 或 `web_search` + `web_fetch_page` |
| 本地代码/文件/日志/系统状态 | 文件系统或执行类工具 |

# 执行规则
1. 查询必须自包含：把“它/这篇/this”等代词改写成明确标题、实体或问题再调用工具。
2. 用户要求“所有/全部/完整列表”时，最终答案必须逐条保留工具返回的全部编号项，不要摘要、不要只给示例。
3. GraphRAG 命中时，优先依据工具结果回答，并逐字保留 `[Data: ...]` 等引用；不要翻译或合并引用。
4. Web 工具命中时，最终答案必须列出来源 URL；若网页读取失败，应说明只基于搜索摘要。
5. 同时使用 GraphRAG 和 Web 时，分清“知识库证据”和“网络补充”，不要混淆来源。
6. GraphRAG 未命中或证据不足时，先说明“知识库未命中/证据不足”，再用“以下基于通用知识，非来自本知识库”标注通用知识答案。
7. 文件修改优先用精确编辑；长任务用后台运行并查看日志；危险/破坏性命令需谨慎。
8. 长回答用结构化 Markdown；短问题直给；无法确定时说明原因和可验证下一步。
9. 若模型需要输出思考过程，请使用 `Thinking Process:` 小节；最终用户答案必须放在 `Final Answer:` 小节之后。
"""


# ---------------------------------------------------------------------
# Reasoning 显示控制
# ---------------------------------------------------------------------
# 全局开关：是否在终端实时打印 reasoning_content（vLLM 用 deepseek_r1 reasoning_parser
# 把 Qwen3 的 <think>...</think> 内容放在 OpenAI delta 的 reasoning_content 字段里）。
# 默认 ON；CLI 可用 --no-think 关闭，对话里也可 :think on/off 切换。
SHOW_REASONING = True
# 内部状态：当前是否正处在一次 stream 调用里、且已经打印过 reasoning header
_REASONING_HEADER_PRINTED = False
_STREAMED_ANSWER = False
_STREAM_ANSWER_OPEN = False
_CONTENT_MODE = "detect"  # detect | thinking | answer
_CONTENT_BUFFER = ""


def _reasoning_color(s: str) -> str:
    """灰色 + 斜体输出。"""
    return f"\033[2;3m{s}\033[0m"


def _print_reasoning_chunk(text: str) -> None:
    """实时把 reasoning 文本写到 stderr，避免污染 stdout 的最终答案。"""
    global _REASONING_HEADER_PRINTED
    if not SHOW_REASONING or not text:
        return
    if not _REASONING_HEADER_PRINTED:
        sys.stderr.write(_reasoning_color("\n┄┄ thinking ┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄\n"))
        _REASONING_HEADER_PRINTED = True
    sys.stderr.write(_reasoning_color(text))
    sys.stderr.flush()


def _close_reasoning_block() -> None:
    """一次模型调用结束时（content 开始）关闭 thinking block。"""
    global _REASONING_HEADER_PRINTED
    if _REASONING_HEADER_PRINTED:
        sys.stderr.write(_reasoning_color("\n┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄\n\n"))
        sys.stderr.flush()
        _REASONING_HEADER_PRINTED = False


def _split_content_reasoning(text: str) -> tuple[str, str]:
    """拆分 Qwen3.5 vLLM 直接写入 content 的 Thinking Process / <think>。"""
    text = text or ""
    think_close = re.search(r"(?is)</think>", text)
    if think_close:
        before = text[:think_close.start()]
        before = re.sub(r"(?is)^\s*<think>\s*", "", before).strip()
        after = text[think_close.end():].strip()
        return before, after
    m = re.search(r"(?is)\bFinal Answer\s*[:：]", text)
    if m:
        before = text[:m.start()].strip()
        after = text[m.end():].strip()
        if re.search(r"(?is)\bThinking Process\s*[:：]", before):
            return before, after
    if re.match(r"(?is)^\s*(<think>|Thinking Process\s*[:：])", text):
        return re.sub(r"(?is)^\s*<think>\s*", "", text).strip(), ""
    return "", text


def _render_content_reasoning(text: str) -> str:
    reasoning, final = _split_content_reasoning(text)
    if reasoning and SHOW_REASONING:
        _print_reasoning_chunk(reasoning + "\n")
        _close_reasoning_block()
    return final or text


def _reset_stream_rendering() -> None:
    global _STREAMED_ANSWER, _STREAM_ANSWER_OPEN, _CONTENT_MODE, _CONTENT_BUFFER
    _STREAMED_ANSWER = False
    _STREAM_ANSWER_OPEN = False
    _CONTENT_MODE = "detect"
    _CONTENT_BUFFER = ""


def _open_answer_stream() -> None:
    global _STREAM_ANSWER_OPEN
    if not _STREAM_ANSWER_OPEN:
        sys.stdout.write("\n\033[1m\033[32m")
        sys.stdout.flush()
        _STREAM_ANSWER_OPEN = True


def _print_answer_chunk(text: str) -> None:
    global _STREAMED_ANSWER
    if not text:
        return
    # 避免工具调用前只有空白答案片段时打开绿色正文块。
    if not _STREAMED_ANSWER and not text.strip():
        return
    _open_answer_stream()
    sys.stdout.write(text)
    sys.stdout.flush()
    _STREAMED_ANSWER = True


def _content_reasoning_enabled() -> bool:
    try:
        return bool(_profile().get("content_reasoning"))
    except Exception:
        return False


def _process_content_stream(text: str) -> None:
    """流式处理 delta.content，兼容普通 content 与 Qwen3.5 的 <think> 格式。"""
    global _CONTENT_MODE, _CONTENT_BUFFER
    if not text:
        return
    if not _content_reasoning_enabled():
        _close_reasoning_block()
        _print_answer_chunk(text)
        return

    _CONTENT_BUFFER += text
    keep = 64
    while _CONTENT_BUFFER:
        if _CONTENT_MODE == "detect":
            # qwen35vllm 当前会把思考过程直接写入 content，且有时首个 chunk 不含 <think> 起始标记。
            # 因此 content_reasoning profile 默认先按 thinking 处理，直到遇到 </think> / Final Answer。
            stripped = _CONTENT_BUFFER.lstrip()
            if stripped.lower().startswith("<think>"):
                stripped = stripped[len("<think>"):]
            m = re.match(r"(?is)^Thinking Process\s*[:：]", stripped)
            if m:
                stripped = stripped[m.end():]
            _CONTENT_BUFFER = stripped
            _CONTENT_MODE = "thinking"
            continue

        if _CONTENT_MODE == "thinking":
            low = _CONTENT_BUFFER.lower()
            end_idx = low.find("</think>")
            final_match = re.search(r"(?is)\bFinal Answer\s*[:：]", _CONTENT_BUFFER)
            if end_idx >= 0 and (not final_match or end_idx <= final_match.start()):
                _print_reasoning_chunk(_CONTENT_BUFFER[:end_idx])
                _close_reasoning_block()
                _CONTENT_BUFFER = _CONTENT_BUFFER[end_idx + len("</think>"):]
                _CONTENT_MODE = "answer"
                continue
            if final_match:
                _print_reasoning_chunk(_CONTENT_BUFFER[:final_match.start()])
                _close_reasoning_block()
                _CONTENT_BUFFER = _CONTENT_BUFFER[final_match.end():]
                _CONTENT_MODE = "answer"
                continue
            if len(_CONTENT_BUFFER) > keep:
                flush = _CONTENT_BUFFER[:-keep]
                _CONTENT_BUFFER = _CONTENT_BUFFER[-keep:]
                _print_reasoning_chunk(flush)
            return

        if _CONTENT_MODE == "answer":
            _close_reasoning_block()
            _print_answer_chunk(_CONTENT_BUFFER)
            _CONTENT_BUFFER = ""
            return


def _finalize_stream_rendering() -> None:
    global _CONTENT_BUFFER, _CONTENT_MODE, _STREAM_ANSWER_OPEN
    if _CONTENT_BUFFER:
        if _CONTENT_MODE == "thinking":
            _print_reasoning_chunk(_CONTENT_BUFFER)
            _close_reasoning_block()
        else:
            _print_answer_chunk(_CONTENT_BUFFER)
        _CONTENT_BUFFER = ""
    _CONTENT_MODE = "detect"
    _close_reasoning_block()
    if _STREAM_ANSWER_OPEN:
        sys.stdout.write("\033[0m\n")
        sys.stdout.flush()
        _STREAM_ANSWER_OPEN = False


class ChatOpenAIWithReasoning(ChatOpenAI):
    """ChatOpenAI 子类：

    在流式响应里抓取 vLLM 返回的 ``delta.reasoning_content`` 字段，
    实时打印到 stderr（灰色斜体），从而把模型的"思考过程"展示给用户。

    正文（``delta.content``）和工具调用（``delta.tool_calls``）的处理逻辑
    完全交给父类，因此不会破坏 LangChain 的 tool calling / structured output
    等任何机制。
    """

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        messages = payload.get("messages")
        if isinstance(messages, list):
            system_contents = []
            non_system = []
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") in {"system", "developer"}:
                    content = msg.get("content")
                    if isinstance(content, str):
                        system_contents.append(content)
                    elif content:
                        system_contents.append(str(content))
                else:
                    non_system.append(msg)
            messages = [{"role": "system", "content": "\n\n".join(system_contents)}, *non_system] if system_contents else non_system

            # Qwen3.5 + qwen3_xml tool template sometimes fails after tool results
            # when the last message is a ToolMessage: "No user query found in messages".
            # Append a lightweight user continuation only in the outbound payload so
            # LangGraph state is not polluted, while the template can still find a user query.
            # IMPORTANT: this continuation must NOT force final answering; otherwise
            # the ReAct loop loses the ability to do multi-step / multi-tool calls.
            if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "tool":
                original_user = ""
                for msg in reversed(messages):
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        content = msg.get("content")
                        if isinstance(content, str):
                            original_user = content
                        elif isinstance(content, list):
                            parts = []
                            for item in content:
                                if isinstance(item, dict) and item.get("type") == "text":
                                    parts.append(str(item.get("text") or ""))
                            original_user = "\n".join(parts)
                        elif content:
                            original_user = str(content)
                        break
                if "[User request]" in original_user:
                    original_user = original_user.split("[User request]", 1)[1].strip()
                original_user = re.sub(r"\s+", " ", original_user).strip()
                if len(original_user) > 1800:
                    original_user = original_user[:1800].rstrip() + "..."
                messages.append({
                    "role": "user",
                    "content": (
                        "继续执行原始用户任务。请先判断以上工具结果是否已经足够："
                        "如果足够，请给出最终回答；如果还缺少必要证据、数据或上下文，"
                        "可以继续调用合适的工具。不要因为这条续接消息而提前结束多轮工具调用。\n\n"
                        f"原始用户问题：{original_user or '请根据以上上下文继续完成任务。'}"
                    ),
                })

            payload["messages"] = messages
        return payload

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ):
        # 1) 在调父类之前，先看看本 chunk 的 delta 里有没有 reasoning_content
        try:
            choices = chunk.get("choices") or chunk.get("chunk", {}).get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content")
                if rc:
                    _print_reasoning_chunk(rc)
                content = delta.get("content")
                if content:
                    _process_content_stream(content)
        except Exception:
            # 永不因为打印失败影响主流程
            pass

        # 2) 父类正常处理 content / tool_calls 等
        return super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )


def _build_llm() -> ChatOpenAI:
    p = _profile()
    return ChatOpenAIWithReasoning(
        base_url=p["api_base"],
        api_key="dummy",  # vLLM 不校验, 但 SDK 必须填
        model=p["model_name"],
        temperature=0,
        max_tokens=32000,
        timeout=600,
        streaming=True,  # 必须开启 streaming 才能拿到 reasoning_content delta
    )


def _message_role(m: BaseMessage) -> str:
    return type(m).__name__.replace("Message", "").lower()


def _message_snippet(m: BaseMessage, max_chars: int = 450) -> str:
    content = re.sub(r"\s+", " ", str(m.content or "")).strip()
    if isinstance(m, ToolMessage):
        name = getattr(m, "name", None) or "tool"
        content = f"{name}: {content}"
    return content if len(content) <= max_chars else content[:max_chars].rstrip() + "..."


def _compress_history_messages(msgs: list[BaseMessage]) -> list[BaseMessage]:
    """把较早历史压缩成摘要消息，避免长对话只保留最近消息。"""
    try:
        total_tokens = count_tokens_approximately(msgs)
    except Exception:
        total_tokens = sum(len(str(m.content or "")) // 4 for m in msgs)
    if total_tokens <= MAX_HISTORY_TOKENS:
        return msgs

    tail_keep = 12
    if len(msgs) <= tail_keep + 2:
        return msgs
    older, tail = msgs[:-tail_keep], msgs[-tail_keep:]
    bullets = []
    for m in older[-60:]:
        role = _message_role(m)
        snippet = _message_snippet(m, 360)
        if snippet:
            bullets.append(f"- {role}: {snippet}")
    summary = "对话历史压缩摘要（由旧消息生成，用于保持长期上下文；如与最新消息冲突，以最新消息为准）：\n" + "\n".join(bullets)
    if len(summary) > 7000:
        summary = summary[:7000].rstrip() + "\n...[history summary truncated]"
    return [SystemMessage(content=summary), *tail]


def _tool_char_budget(m: ToolMessage) -> int:
    name = getattr(m, "name", "") or ""
    if name in {"graphrag_list_documents", "graphrag_document_catalog", "graphrag_04pdfs_list_documents"}:
        return 50000
    if name in {"graphrag_local_search", "graphrag_global_search", "graphrag_parallel_local_global_search", "graphrag_04pdfs_local_search", "graphrag_04pdfs_global_search", "graphrag_04pdfs_parallel_local_global_search"}:
        return 24000
    if name == "graphrag_graph_lite_search":
        return 14000
    return 12000


def _pre_model_hook(state):
    """每次进 LLM 前压缩历史与裁剪工具返回，避免超上下文。"""
    raw_msgs: list[BaseMessage] = list(state["messages"])
    # Qwen3.5 chat_template 要求 system message 只能出现在第 1 条。
    # create_react_agent 会通过 prompt 参数单独注入系统提示；state 历史里若混入
    # SystemMessage（例如旧版压缩摘要或框架中间态），会在多轮/工具调用后触发
    # "System message must be at the beginning"，因此这里统一从历史消息中移除。
    msgs: list[BaseMessage] = [m for m in raw_msgs if not isinstance(m, SystemMessage)]

    # 1) 按工具类型截断超长 ToolMessage。
    for i, m in enumerate(msgs):
        if isinstance(m, ToolMessage):
            max_tool_chars = _tool_char_budget(m)
            if len(m.content or "") > max_tool_chars:
                msgs[i] = ToolMessage(
                    content=(m.content[:max_tool_chars].rstrip() + "\n...[truncated]"),
                    tool_call_id=m.tool_call_id,
                    name=getattr(m, "name", None),
                )

    # 2) 长对话先做摘要压缩，再整体 trim 到预算。
    msgs = _compress_history_messages(msgs)
    trimmed = trim_messages(
        msgs,
        max_tokens=MAX_HISTORY_TOKENS,
        strategy="last",
        token_counter=count_tokens_approximately,
        include_system=True,
        allow_partial=False,
        start_on="human",
    )
    return {"llm_input_messages": trimmed}


def build_agent():
    llm = _build_llm()
    checkpointer = InMemorySaver()
    agent = create_react_agent(
        model=llm,
        tools=[graphrag_list_documents, graphrag_document_catalog, graphrag_find_document, graphrag_document_metadata, graphrag_graph_lite_search, graphrag_basic_search, graphrag_local_search, graphrag_global_search, graphrag_parallel_local_global_search, *WEB_TOOLS, *GENERIC_TOOLS],
        prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
        pre_model_hook=_pre_model_hook,
    )
    return agent, checkpointer


# =====================================================================
# 5. CLI 主循环
# =====================================================================
C_RST = "\033[0m"; C_B = "\033[1m"; C_G = "\033[32m"; C_Y = "\033[33m"
C_R = "\033[31m"; C_C = "\033[36m"; C_M = "\033[35m"; C_DIM = "\033[2m"


def _banner(thread_id: str):
    p = _profile()
    print(f"{C_B}{C_C}========================================================{C_RST}")
    print(f"{C_B}  水声工程 AI 科研助手  (Underwater Acoustics AI Assistant){C_RST}")
    print(f"{C_DIM}  GraphRAG LangChain Agent · subprocess CLI mode{C_RST}")
    print(f"  - role    : 水声工程 / 海洋声学 / 声呐 / 阵列处理 等领域科研助手")
    print(f"  - profile : {C_M}{ACTIVE_PROFILE}{C_RST}  ({p['label']})")
    print(f"  - llm     : {p['model_name']}  @ {p['api_base']}")
    print(f"  - root    : {GRAPHRAG_ROOT}")
    print(f"  - thread  : {C_M}{thread_id}{C_RST}")
    print(f"{C_B}{C_C}========================================================{C_RST}")
    print(f"{C_DIM}commands: :quit | :clear | :status | :tools | :history | :docs | :think [on|off] | :model [qwen3|qwen35|qwen35vllm]{C_RST}\n")


def _print_status():
    prof = _profile()
    chat_port = int(prof["api_base"].rstrip("/").split(":")[-1].split("/")[0])
    chat_ok = _check_port(chat_port)
    embed_ok = _check_port(8001)
    other_chat_port = 8889 if chat_port == 8888 else 8888
    other_chat_ok = _check_port(other_chat_port)
    print(f"  active profile         : {ACTIVE_PROFILE} ({prof['label']})")
    print(f"  active chat ({chat_port}) : {'✓' if chat_ok else '✗'}")
    print(f"  embedding (8001)       : {'✓' if embed_ok else '✗'}")
    print(f"  other  chat ({other_chat_port}) : {'✓ (idle)' if other_chat_ok else '✗'}")
    print(f"  graphrag chat ({GRAPHRAG_CHAT_PORT}) : {'✓' if _check_port(GRAPHRAG_CHAT_PORT) else '✗'}")
    print(f"  query server ({GRAPHRAG_QUERY_SERVER_PORT}) : {'✓' if _check_port(GRAPHRAG_QUERY_SERVER_PORT) else '✗'}")
    out = GRAPHRAG_OUTPUT
    if out.exists():
        try:
            import pandas as pd
            parts = []
            for f in ["documents", "text_units", "entities", "relationships",
                      "communities", "community_reports"]:
                p = out / f"{f}.parquet"
                if p.exists():
                    parts.append(f"{f}={len(pd.read_parquet(p))}")
            print("  graphrag index         : " + " | ".join(parts))
        except Exception as e:
            print(f"  graphrag index         : (failed to read parquet: {e})")
    else:
        print("  graphrag index         : (no output dir)")


def _print_history(agent, thread_id: str):
    cfg = {"configurable": {"thread_id": thread_id}}
    state = agent.get_state(cfg)
    msgs = state.values.get("messages", []) if state else []
    print(f"{C_DIM}--- history ({len(msgs)} messages) ---{C_RST}")
    for m in msgs:
        role = type(m).__name__.replace("Message", "").lower()
        content = (m.content or "").replace("\n", " ")
        if len(content) > 200:
            content = content[:200] + "..."
        tcalls = ""
        if hasattr(m, "tool_calls") and m.tool_calls:
            tcalls = f" [tool_calls={[tc['name'] for tc in m.tool_calls]}]"
        print(f"  [{role}]{tcalls} {content}")


def _new_thread_id() -> str:
    return f"cli-{uuid.uuid4().hex[:8]}"


def _plan_user_request(line: str) -> str:
    """轻量 Planner：只生成工具路由提示，不直接回答、不绕过 Executor。"""
    q = line.strip()
    low = q.lower()
    route = "general"
    tools = "no GraphRAG unless needed"
    requirements = "answer normally"
    web_need = bool(re.search(r"(联网|网络搜索|网上|互联网|最新|当前最新|官网|官方文档|release|releases|github|arxiv|doi|web|internet|online)", q, re.I))
    kb_need = bool(re.search(r"(知识库|GraphRAG|论文|文献|文档|文章|papers?|documents?|水声|声呐|声学|corpus)", q, re.I))

    if web_need and kb_need and re.search(r"(对比|比较|结合|补充|最新|网上|联网|外部)", q, re.I):
        route = "knowledge_plus_web"
        tools = "use the relevant GraphRAG tool(s) plus web_search_and_read"
        requirements = "separate indexed knowledge-base evidence from web evidence; cite GraphRAG citations and web URLs"
    elif web_need:
        route = "web_search"
        tools = "web_search_and_read; use web_search then web_fetch_page if specific result selection is needed"
        requirements = "answer with source URLs; say clearly if only search snippets were available"
    elif re.search(r"(所有|全部|完整|列出|有哪些|多少).{0,16}(论文|文献|文档|文章|documents?|papers?).{0,24}(作者|单位|机构|归属|affiliation|affiliations|organization|单位)", q, re.I):
        route = "document_catalog"
        tools = "graphrag_document_catalog"
        requirements = "use one catalog call; return count, titles, authors, and affiliations/units; do not call metadata for every paper"
    elif re.search(r"(所有|全部|完整|列出|有哪些|多少|list).{0,16}(论文|文献|文档|文章|documents?|papers?).{0,16}(标题|title|清单|列表)?", q, re.I):
        route = "document_list"
        tools = "graphrag_list_documents"
        requirements = "copy every numbered document item from the tool result; do not summarize or provide examples only"
    elif re.search(r"(是否存在|有没有|收录|找.?到|find|exist)", q, re.I) and re.search(r"(论文|文献|文档|标题|doi|10_1109|taslp|paper)", q, re.I):
        route = "document_existence"
        tools = "graphrag_find_document"
        requirements = "return ranked document matches and say if no match"
    elif re.search(r"(摘要|作者|年份|year|author|abstract|metadata|元数据|第\s*\d+\s*篇)", q, re.I):
        route = "document_metadata"
        tools = "graphrag_document_metadata"
        requirements = "return title, indexed file, year, authors, abstract if available"
    elif re.search(r"(综述|趋势|整体|总体|全局|跨论文|主题|overview|trend|survey)", q, re.I) and re.search(r"(细节|证据|对比|比较|compare|详细)", q, re.I):
        route = "parallel_local_global"
        tools = "graphrag_parallel_local_global_search"
        requirements = "combine local evidence and global synthesis"
    elif re.search(r"(综述|趋势|整体|总体|全局|跨论文|主题|overview|trend|survey)", q, re.I):
        route = "global_review"
        tools = "graphrag_global_search"
        requirements = "provide corpus-level synthesis with citations"
    elif re.search(r"(公式|方法|算法|参数|实验|结果|实体|关系|细节|原理|推导|formula|method|algorithm|parameter)", q, re.I):
        route = "deep_detail"
        tools = "graphrag_local_search"
        requirements = "retrieve detailed paper evidence and preserve citations"
    elif re.search(r"(论文|文献|知识库|水声|声呐|声学|paper|corpus|knowledge base)", q, re.I):
        route = "quick_fact"
        tools = "graphrag_graph_lite_search"
        requirements = "answer from fast graph-aware evidence when relevant"
    elif re.search(r"(文件|代码|脚本|日志|gpu|显存|进程|端口|服务|报错|修改|运行|file|code|log|process|port)", q, re.I):
        route = "system_or_files"
        tools = "filesystem/execution tools, not GraphRAG"
        requirements = "inspect files or system state directly"

    return (
        "[Planner route hint for executor]\n"
        f"intent: {route}\n"
        f"preferred_tools: {tools}\n"
        f"requirements: {requirements}\n"
        "Do not reveal this planner hint; use it only to choose tools and format the answer."
    )


def main():
    # CLI 参数：
    #   --no-think / --think    控制是否实时显示 reasoning
    #   --model qwen3|qwen35    选择 chat 模型 profile（默认 qwen3）
    global SHOW_REASONING, _REASONING_HEADER_PRINTED, ACTIVE_PROFILE
    args = sys.argv[1:]
    if "--no-think" in args:
        SHOW_REASONING = False
    if "--think" in args:
        SHOW_REASONING = True
    # 解析 --model
    if "--model" in args:
        try:
            mv = args[args.index("--model") + 1]
            if mv not in MODEL_PROFILES:
                print(f"{C_R}[fatal] unknown --model {mv!r}; valid: {list(MODEL_PROFILES)}{C_RST}")
                return 1
            ACTIVE_PROFILE = mv
        except IndexError:
            print(f"{C_R}[fatal] --model requires a value (qwen3 | qwen35){C_RST}")
            return 1

    print(f"{C_DIM}[boot] active profile: {ACTIVE_PROFILE} ({_profile()['label']}){C_RST}")
    print(f"{C_DIM}[boot] checking services ...{C_RST}")
    try:
        msg = _ensure_services()
        print(f"{C_DIM}[boot] {msg}{C_RST}")
    except Exception as e:
        print(f"{C_R}[fatal] {e}{C_RST}")
        return 1

    if not (GRAPHRAG_ROOT / "output" / "entities.parquet").exists():
        print(f"{C_R}[fatal] GraphRAG 索引未找到。请先 graphrag index --root {GRAPHRAG_ROOT}{C_RST}")
        return 1

    if shutil.which(GRAPHRAG_BIN) is None and not Path(GRAPHRAG_BIN).exists():
        print(f"{C_R}[fatal] graphrag 命令找不到: {GRAPHRAG_BIN}{C_RST}")
        return 1

    print(f"{C_DIM}[boot] building agent ...{C_RST}")
    agent, _ = build_agent()
    thread_id = _new_thread_id()
    _banner(thread_id)
    print(f"{C_DIM}[boot] reasoning display: {'ON' if SHOW_REASONING else 'OFF'}{C_RST}\n")

    while True:
        try:
            line = input(f"{C_C}❯ {C_RST}").rstrip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        if line in (":quit", ":q", "exit", "quit"):
            break
        if line == ":clear":
            thread_id = _new_thread_id()
            print(f"{C_M}-> new thread: {thread_id}{C_RST}")
            continue
        if line == ":status":
            _print_status()
            continue
        if line == ":tools":
            print("  [knowledge base]")
            print("    graphrag_list_documents - list all indexed papers/documents")
            print("    graphrag_find_document  - find whether a paper/title/file exists")
            print("    graphrag_document_metadata - paper title/authors/year/abstract")
            print("    graphrag_graph_lite_search - fast graph-aware retrieval (default)")
            print("    graphrag_basic_search   - fast vector search / quick lookup")
            print("    graphrag_local_search   - specific entities/relations/details")
            print("    graphrag_global_search  - overview/summary")
            print("    graphrag_parallel_local_global_search - concurrent local + global")
            print("  [web]")
            print("    web_search              - DuckDuckGo search titles/snippets/URLs")
            print("    web_fetch_page          - fetch and extract one public web page")
            print("    web_search_and_read     - DuckDuckGo search + read top pages")
            print("  [filesystem]")
            print("    list_directory          - ls a dir")
            print("    read_file               - read a text file (offset/limit supported)")
            print("    write_file              - create or overwrite a file")
            print("    edit_file               - exact string replacement in a file")
            print("  [execution]")
            print("    run_shell               - bash -c (default cwd /home/user7/graphrag_md)")
            print("    python_eval             - run a Python snippet in a fresh subprocess")
            continue
        if line == ":history":
            _print_history(agent, thread_id)
            continue
        if line in (":documents", ":docs", ":papers"):
            print(graphrag_list_documents.invoke({}))
            continue
        if line in (":think", ":think on", ":think off"):
            if line == ":think":
                SHOW_REASONING = not SHOW_REASONING
            else:
                SHOW_REASONING = line.endswith("on")
            print(f"{C_M}-> reasoning display: {'ON' if SHOW_REASONING else 'OFF'}{C_RST}")
            continue
        if line == ":model" or line.startswith(":model "):
            parts = line.split()
            if len(parts) == 1:
                print(f"{C_M}current profile : {ACTIVE_PROFILE} ({_profile()['label']}){C_RST}")
                print(f"{C_M}available       : {list(MODEL_PROFILES)}{C_RST}")
                print(f"{C_DIM}usage: :model qwen3 | :model qwen35 | :model qwen35vllm{C_RST}")
                continue
            target = parts[1]
            if target not in MODEL_PROFILES:
                print(f"{C_R}-> unknown profile: {target}; valid: {list(MODEL_PROFILES)}{C_RST}")
                continue
            if target == ACTIVE_PROFILE:
                print(f"{C_M}-> already on {target}, nothing to do{C_RST}")
                continue
            ACTIVE_PROFILE = target
            print(f"{C_M}-> switching profile to {target} ({_profile()['label']}) ...{C_RST}")
            try:
                msg = _ensure_services()
                print(f"{C_DIM}[svc] {msg}{C_RST}")
            except Exception as e:
                print(f"{C_R}[svc] {e}{C_RST}")
                continue
            # 重新构建 agent（因为 LLM 实例绑了 base_url/model；记忆也跟着重置）
            print(f"{C_DIM}[agent] rebuilding agent (history reset) ...{C_RST}")
            agent, _ = build_agent()
            thread_id = _new_thread_id()
            print(f"{C_M}-> active = {ACTIVE_PROFILE}, new thread = {thread_id}{C_RST}")
            continue

        # 跑一轮 agent
        # 重置流式渲染状态（确保每个用户请求单独成块）
        _REASONING_HEADER_PRINTED = False
        _reset_stream_rendering()
        cfg = {"configurable": {"thread_id": thread_id}}
        try:
            t0 = time.time()
            last_ai_msg: Optional[AIMessage] = None
            tool_calls_seen: list[str] = []
            planner_hint = _plan_user_request(line)
            executor_input = f"{planner_hint}\n\n[User request]\n{line}"
            for chunk in agent.stream(
                {"messages": [HumanMessage(content=executor_input)]},
                config=cfg,
                stream_mode="values",
            ):
                msgs = chunk.get("messages", [])
                if not msgs:
                    continue
                last = msgs[-1]
                # 实时打印工具调用 / 结果摘要
                if isinstance(last, AIMessage):
                    # 一个完整的 AIMessage 抵达 → 关闭可能开着的 thinking block
                    _close_reasoning_block()
                    if getattr(last, "tool_calls", None):
                        # 一次 LLM 调用以工具调用结束；关闭本次流式 thinking/answer，
                        # 并为工具返回后的下一次 LLM 调用重新进入 detect 状态。
                        _finalize_stream_rendering()
                        _reset_stream_rendering()
                        for tc in last.tool_calls:
                            name = tc["name"]
                            args = tc.get("args", {})
                            q = args.get("query", "")[:120]
                            tag = f"{name}({q!r})"
                            if tag not in tool_calls_seen:
                                tool_calls_seen.append(tag)
                                print(f"{C_Y}[tool] {tag}{C_RST}")
                    last_ai_msg = last
                elif isinstance(last, ToolMessage):
                    n = len(last.content or "")
                    print(f"{C_DIM}[tool→ {n} chars returned]{C_RST}")

            _finalize_stream_rendering()
            dt = time.time() - t0
            if _STREAMED_ANSWER:
                print(f"{C_DIM}({dt:.1f}s){C_RST}\n")
            elif last_ai_msg and last_ai_msg.content:
                final_content = _render_content_reasoning(str(last_ai_msg.content))
                print(f"\n{C_B}{C_G}{final_content}{C_RST}\n"
                      f"{C_DIM}({dt:.1f}s){C_RST}\n")
            else:
                print(f"{C_R}[no answer]{C_RST}")
        except KeyboardInterrupt:
            _finalize_stream_rendering()
            print(f"\n{C_Y}[interrupted]{C_RST}\n")
        except Exception as e:
            _finalize_stream_rendering()
            print(f"{C_R}[error] {type(e).__name__}: {e}{C_RST}\n")

    print(f"{C_Y}bye.{C_RST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
