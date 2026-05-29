"""Web search tools for the LangChain Agent.

DuckDuckGo is used as the no-API-key search backend. Page fetching uses
trafilatura first and falls back to BeautifulSoup/plain text extraction.
"""
from __future__ import annotations

import html
import ipaddress
import re
import socket
import urllib.request
from typing import Any
from urllib.parse import urlparse

from langchain_core.tools import tool


MAX_SEARCH_RESULTS = 8
DEFAULT_SEARCH_RESULTS = 5
DEFAULT_FETCH_CHARS = 16000
DEFAULT_READ_TOP_N = 3
_SEARCH_CACHE: dict[tuple[str, int, str, str], list[dict[str, str]]] = {}
_FETCH_CACHE: dict[str, str] = {}


_BLOCKED_SCHEMES = {"file", "ftp", "data", "javascript", "about"}
_BLOCKED_HOSTS = {"localhost", "localhost.localdomain"}
_BLOCKED_PRIVATE_NETS = tuple(
    ipaddress.ip_network(n)
    for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8", "169.254.0.0/16", "::1/128", "fc00::/7", "fe80::/10")
)


def _is_blocked_ip(ip: ipaddress._BaseAddress) -> bool:
    return (
        ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
        or any(ip in net for net in _BLOCKED_PRIVATE_NETS)
    )


def _shorten(text: Any, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "..."


def _safe_int(value: Any, default: int, min_value: int, max_value: int) -> int:
    try:
        value = int(value)
    except Exception:
        value = default
    return max(min_value, min(max_value, value))


def _validate_public_url(url: str) -> str:
    url = str(url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme.lower() in _BLOCKED_SCHEMES:
        raise ValueError(f"blocked URL scheme: {parsed.scheme}")
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("only http/https URLs are allowed")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("URL host is empty")
    if host in _BLOCKED_HOSTS:
        raise ValueError(f"blocked host: {host}")
    try:
        ip = ipaddress.ip_address(host)
        if _is_blocked_ip(ip):
            raise ValueError(f"blocked non-public IP: {host}")
    except ValueError as e:
        if "blocked" in str(e):
            raise
        # Not a literal IP; resolve a small subset to avoid localhost/private SSRF.
        try:
            infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
            for info in infos[:4]:
                ip = ipaddress.ip_address(info[4][0])
                if _is_blocked_ip(ip):
                    raise ValueError(f"blocked host resolving to non-public IP: {host}")
        except socket.gaierror:
            pass
    return url


def _ddg_text(query: str, max_results: int, region: str, timelimit: str) -> list[dict[str, str]]:
    try:
        from ddgs import DDGS  # type: ignore
    except Exception:
        try:
            from duckduckgo_search import DDGS  # type: ignore
        except Exception as e:
            raise RuntimeError("ddgs/duckduckgo-search is not installed in the active Python environment") from e

    kwargs: dict[str, Any] = {
        "region": region or "wt-wt",
        "safesearch": "moderate",
        "max_results": max_results,
    }
    if timelimit:
        kwargs["timelimit"] = timelimit

    rows: list[dict[str, str]] = []
    with DDGS() as ddgs:
        for item in ddgs.text(query, **kwargs) or []:
            title = str(item.get("title") or item.get("heading") or "").strip()
            url = str(item.get("href") or item.get("url") or "").strip()
            snippet = str(item.get("body") or item.get("snippet") or "").strip()
            if title or url or snippet:
                rows.append({"title": title, "url": url, "snippet": snippet})
            if len(rows) >= max_results:
                break
    return rows


def _format_results(query: str, rows: list[dict[str, str]]) -> str:
    if not rows:
        return f"[web_search returned empty] query={query!r}"
    lines = [f"DuckDuckGo search results for: {query}", ""]
    for i, r in enumerate(rows, 1):
        lines.append(f"[{i}] {r.get('title') or '(untitled)'}")
        lines.append(f"url: {r.get('url') or ''}")
        if r.get("snippet"):
            lines.append(f"snippet: {_shorten(r['snippet'], 650)}")
        lines.append("")
    lines.append("Use these URLs as web sources. If deeper evidence is needed, call web_fetch_page with a selected URL.")
    return "\n".join(lines).strip()


def _search_rows(query: str, max_results: int = DEFAULT_SEARCH_RESULTS, region: str = "wt-wt", timelimit: str = "") -> list[dict[str, str]]:
    query = re.sub(r"\s+", " ", str(query or "")).strip()
    if not query:
        raise ValueError("query is required")
    max_results = _safe_int(max_results, DEFAULT_SEARCH_RESULTS, 1, MAX_SEARCH_RESULTS)
    key = (query.lower(), max_results, region or "wt-wt", timelimit or "")
    if key in _SEARCH_CACHE:
        return _SEARCH_CACHE[key]
    rows = _ddg_text(query, max_results=max_results, region=region or "wt-wt", timelimit=timelimit or "")
    _SEARCH_CACHE[key] = rows
    return rows


def _extract_text_from_html(raw: bytes, url: str, max_chars: int) -> str:
    html_text = raw.decode("utf-8", errors="replace")
    try:
        import trafilatura  # type: ignore
        extracted = trafilatura.extract(
            html_text,
            url=url,
            include_comments=False,
            include_tables=True,
            output_format="txt",
        )
        if extracted and extracted.strip():
            return extracted.strip()[:max_chars]
    except Exception:
        pass
    try:
        from bs4 import BeautifulSoup  # type: ignore
        soup = BeautifulSoup(html_text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        body = soup.get_text("\n", strip=True)
        text = f"{title}\n\n{body}" if title else body
        text = html.unescape(re.sub(r"\n{3,}", "\n\n", text)).strip()
        return text[:max_chars]
    except Exception:
        return html_text[:max_chars]


def _fetch_text(url: str, max_chars: int = DEFAULT_FETCH_CHARS, timeout: int = 20) -> str:
    url = _validate_public_url(url)
    max_chars = _safe_int(max_chars, DEFAULT_FETCH_CHARS, 1000, 50000)
    if url in _FETCH_CACHE:
        return _FETCH_CACHE[url][:max_chars]
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 CodeBuddy-Agent-WebTools/1.0",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content_type = resp.headers.get("Content-Type", "")
        raw = resp.read(2_000_000)
    if not any(t in content_type.lower() for t in ("text/", "html", "xml", "json", "markdown")):
        raise ValueError(f"unsupported content type: {content_type or 'unknown'}")
    text = _extract_text_from_html(raw, url, max_chars=50000)
    _FETCH_CACHE[url] = text
    return text[:max_chars]


@tool
def web_search(query: str, max_results: int = DEFAULT_SEARCH_RESULTS, region: str = "wt-wt", timelimit: str = "") -> str:
    """Search the public web with DuckDuckGo and return titles, snippets, and URLs.

    Use for current/latest information, external references, official docs,
    GitHub/release/version questions, arXiv/DOI lookup, or when the user
    explicitly asks to search the web. This does not read full pages; use
    web_fetch_page for selected URLs or web_search_and_read for quick synthesis.
    timelimit may be d/w/m/y when recency is needed.
    """
    try:
        rows = _search_rows(query, max_results=max_results, region=region, timelimit=timelimit)
        return _format_results(query, rows)
    except Exception as e:
        return f"[web_search FAILED: {type(e).__name__}: {e}]"


@tool
def web_fetch_page(url: str, max_chars: int = DEFAULT_FETCH_CHARS) -> str:
    """Fetch one public http/https web page and extract readable text with its URL.

    Use after web_search when a result needs verification or summarization.
    Localhost/private-network/file URLs are blocked. Always cite the source URL
    when using this tool's content in the final answer.
    """
    try:
        text = _fetch_text(url, max_chars=max_chars)
        return f"Source URL: {url}\n\n{text}" if text else f"[web_fetch_page returned empty] url={url}"
    except Exception as e:
        return f"[web_fetch_page FAILED: {type(e).__name__}: {e}]"


@tool
def web_search_and_read(query: str, max_results: int = DEFAULT_SEARCH_RESULTS, read_top_n: int = DEFAULT_READ_TOP_N) -> str:
    """Search DuckDuckGo and read the top public pages for a compact web evidence pack.

    Use for questions that need up-to-date web evidence and a concise summary
    context, such as latest library support, official documentation, releases,
    or recent external research. Final answers must include the source URLs.
    """
    try:
        max_results = _safe_int(max_results, DEFAULT_SEARCH_RESULTS, 1, MAX_SEARCH_RESULTS)
        read_top_n = _safe_int(read_top_n, DEFAULT_READ_TOP_N, 1, max_results)
        rows = _search_rows(query, max_results=max_results)
        parts = [_format_results(query, rows), "", "# Read pages"]
        for i, r in enumerate(rows[:read_top_n], 1):
            url = r.get("url") or ""
            if not url:
                continue
            parts.append(f"\n## Page {i}: {r.get('title') or '(untitled)'}")
            parts.append(f"Source URL: {url}")
            try:
                parts.append(_fetch_text(url, max_chars=7000))
            except Exception as e:
                parts.append(f"[fetch failed: {type(e).__name__}: {e}]")
        return "\n".join(parts).strip()
    except Exception as e:
        return f"[web_search_and_read FAILED: {type(e).__name__}: {e}]"


WEB_TOOLS = [web_search, web_fetch_page, web_search_and_read]
