"""
agent_tools.py
==============

通用工具集合，给 LangChain Agent 使用。

包含 6 个工具：
  - list_directory   : 列目录
  - read_file        : 读文件（支持行号偏移/限制）
  - write_file       : 创建/覆盖文件
  - edit_file        : 字符串精确替换
  - run_shell        : 执行 bash
  - python_eval      : 执行一段 Python 代码并捕获 stdout/异常

注意：本模块不做白/黑名单限制，仅有最小必要的安全/正确性保障：
  - subprocess 默认 timeout，避免挂死
  - stdout/stderr 截断到 16KB，避免 prompt 爆炸
  - 路径自动展开 ~ 与 $VAR
"""
from __future__ import annotations

import io
import os
import sys
import shlex
import tempfile
import subprocess
import textwrap
import traceback
from pathlib import Path

from langchain_core.tools import tool


# =====================================================================
# 通用常量
# =====================================================================
DEFAULT_CWD = "/home/user7/graphrag_md"
DEFAULT_TIMEOUT = 120
MAX_TIMEOUT = 600
MAX_OUTPUT_BYTES = 16 * 1024  # 16 KB


def _expand(p: str) -> str:
    return os.path.expandvars(os.path.expanduser(p))


def _truncate(s: str, n: int = MAX_OUTPUT_BYTES) -> str:
    if s is None:
        return ""
    if len(s) <= n:
        return s
    return s[:n] + f"\n...[TRUNCATED, total {len(s)} bytes]"


def _clean_env() -> dict:
    """返回一份去掉代理变量的环境，避免 litellm/httpx socks 依赖崩溃。"""
    env = os.environ.copy()
    for v in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
              "ALL_PROXY", "all_proxy"):
        env.pop(v, None)
    return env


# =====================================================================
# 1. list_directory
# =====================================================================
@tool
def list_directory(path: str = ".", show_hidden: bool = False) -> str:
    """List contents of a directory.

    Use this to inspect what files/dirs exist before reading or editing.
    在水声科研场景下，常见用法：
      - 看 OCR 出来的论文 markdown 目录：list_directory("/home/user7/graphrag_md/input/test_pdf_ocr")
      - 看 GraphRAG 索引产物：list_directory("/home/user7/graphrag_md/output")
      - 看用户的水声数据集 / 模型训练目录、code 仓库等

    Args:
        path: Directory path. Default: current working dir of the agent
              (which is /home/user7/graphrag_md). Supports ~ and $VARS.
        show_hidden: Whether to include dotfiles (default False).

    Returns:
        A multi-line listing similar to `ls -la --color=never`, including
        size, modification time, and a trailing slash on directories.
        On error, a message starting with [error: ...].
    """
    try:
        target = Path(_expand(path))
        if not target.exists():
            return f"[error: path not found: {target}]"
        if not target.is_dir():
            return f"[error: not a directory: {target}]"
        rows = []
        for child in sorted(target.iterdir(), key=lambda p: p.name):
            if not show_hidden and child.name.startswith("."):
                continue
            try:
                st = child.stat()
                size = st.st_size
                mtime = __import__("datetime").datetime.fromtimestamp(
                    st.st_mtime).strftime("%Y-%m-%d %H:%M")
                marker = "/" if child.is_dir() else ""
                rows.append(f"{size:>12d}  {mtime}  {child.name}{marker}")
            except Exception as e:
                rows.append(f"           ?  ?                   {child.name}  [stat error: {e}]")
        if not rows:
            return f"(empty: {target})"
        header = f"# listing of {target} ({len(rows)} items)\n"
        return header + "\n".join(rows)
    except Exception as e:
        return f"[error: {type(e).__name__}: {e}]"


# =====================================================================
# 2. read_file
# =====================================================================
@tool
def read_file(path: str, offset: int = 0, limit: int = 0) -> str:
    """Read a text file and return its contents with line numbers.

    Use this to inspect source code, configs, logs, OCR markdown output, etc.
    水声科研场景下，常见用法：
      - 读 OCR 后的论文 markdown：read_file("/home/user7/graphrag_md/input/test_pdf_ocr/xxx.md")
      - 读用户的水声处理代码 (.py)、配置 (yaml/toml)、训练日志
      - 大文件分页：先 read_file(path, offset=0, limit=200) 再翻页

    Args:
        path: File path. Supports ~ and $VARS.
        offset: 0-based line offset to start from. Default 0 (file start).
        limit: Maximum number of lines to read. 0 means "read all" (default).

    Returns:
        File contents prefixed with line numbers, in the form `   42: <code>`.
        Binary files are detected and refused.
    """
    try:
        target = Path(_expand(path))
        if not target.exists():
            return f"[error: file not found: {target}]"
        if not target.is_file():
            return f"[error: not a regular file: {target}]"
        # 简单二进制探测：读前 4KB 看 NUL
        with open(target, "rb") as fb:
            head = fb.read(4096)
        if b"\x00" in head:
            return f"[error: looks like a binary file: {target}]"
        with open(target, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        total = len(lines)
        start = max(0, offset)
        end = total if limit <= 0 else min(total, start + limit)
        chunk = lines[start:end]
        # 加行号
        numbered = [f"{i + 1:>6d}: {line.rstrip(chr(10))}" for i, line in enumerate(chunk, start=start)]
        body = "\n".join(numbered)
        meta = f"# {target}  (showing lines {start + 1}-{end} of {total})"
        return _truncate(meta + "\n" + body)
    except Exception as e:
        return f"[error: {type(e).__name__}: {e}]"


# =====================================================================
# 3. write_file
# =====================================================================
@tool
def write_file(path: str, content: str) -> str:
    """Create or OVERWRITE a file with the given content.

    Use this to create new files. To MODIFY part of an existing file,
    prefer `edit_file` (string replacement) — overwriting the whole file
    risks losing context.

    水声科研场景常见用法：
      - 生成一份新的实验脚本 / 数据预处理代码 / Python notebook
      - 写一段 LaTeX 公式说明 / 论文笔记到 .md
      - 落盘配置文件（yaml/json/toml）

    Args:
        path: Target file path. Parent directories will be created as needed.
        content: Full file content. UTF-8 encoded.

    Returns:
        A confirmation line with byte count, or [error: ...].
    """
    try:
        target = Path(_expand(path))
        target.parent.mkdir(parents=True, exist_ok=True)
        existed = target.exists()
        target.write_text(content, encoding="utf-8")
        n = len(content.encode("utf-8"))
        verb = "overwrote" if existed else "created"
        return f"[ok] {verb} {target} ({n} bytes, {content.count(chr(10)) + 1} lines)"
    except Exception as e:
        return f"[error: {type(e).__name__}: {e}]"


# =====================================================================
# 4. edit_file
# =====================================================================
@tool
def edit_file(path: str, old_str: str, new_str: str, occurrence: int = 1) -> str:
    """Edit a file by exact string replacement.

    `old_str` MUST appear in the file `occurrence` times (default 1) — if it
    appears a different number of times, the edit is REJECTED to prevent
    ambiguous replacements. Pass `occurrence=-1` to replace ALL occurrences.

    Use this for surgical edits. To create a new file or rewrite from scratch,
    use `write_file`.

    水声科研场景常见用法：
      - 改 GraphRAG settings.yaml（chunk size、entity types、模型路径等）
      - 调整水声处理脚本的某个参数（采样率、阵元数、波束角度等）
      - 修正用户代码里的 bug

    最佳实践：编辑前若不确定 old_str 的精确字节，先 read_file 核对再改。

    Args:
        path: File path.
        old_str: Exact string to find. Whitespace and indentation matter.
        new_str: Replacement string. Use empty string "" to delete.
        occurrence: Required exact count of matches (default 1). Use -1 to
                    replace all matches without a count check.

    Returns:
        A confirmation with the number of replacements done, or [error: ...].
    """
    try:
        target = Path(_expand(path))
        if not target.exists():
            return f"[error: file not found: {target}]"
        text = target.read_text(encoding="utf-8")
        n = text.count(old_str)
        if n == 0:
            preview = (old_str[:120] + "...") if len(old_str) > 120 else old_str
            return f"[error: old_str not found in {target}. searched for: {preview!r}]"
        if occurrence != -1 and n != occurrence:
            return (f"[error: ambiguous edit: old_str appears {n} times in {target} "
                    f"but expected {occurrence}. "
                    f"Either pass occurrence={n} (or -1 for all), "
                    f"or expand old_str with more surrounding context to make it unique.]")
        replaced = text.replace(old_str, new_str) if occurrence == -1 \
            else text.replace(old_str, new_str, occurrence)
        target.write_text(replaced, encoding="utf-8")
        delta = len(replaced) - len(text)
        return f"[ok] edited {target}: {n} replacement(s), Δbytes={delta:+d}"
    except Exception as e:
        return f"[error: {type(e).__name__}: {e}]"


# =====================================================================
# 5. run_shell
# =====================================================================
@tool
def run_shell(command: str, cwd: str = DEFAULT_CWD, timeout: int = DEFAULT_TIMEOUT) -> str:
    """Execute a bash command and return its combined stdout+stderr.

    Use for system inspection (ls, find, grep, ps, df, nvidia-smi),
    git, building, simple sysadmin etc.

    水声科研场景常见用法：
      - 跨论文 .md 文件做关键词检索（grep -rn 'matched-field' input/）
      - 看 GPU / 服务状态（nvidia-smi、bash start_services.sh status）
      - 启动 OCR 批处理 / 重新索引（用 nohup ... > log 2>&1 & 异步跑）
      - 调用 graphrag CLI 做一些 query 之外的命令（init/update/prompt-tune 等）

    For long-running jobs (>10 min) prefer to launch them with `nohup ... &`
    and then poll their log file with subsequent calls.

    Args:
        command: A shell-syntax command line. Will be invoked via `bash -c`.
        cwd: Working directory. Default /home/user7/graphrag_md.
        timeout: Seconds before the call is killed (default 120, max 600).

    Returns:
        Combined output, prefixed by an [exit=N] line. Truncated to 16KB.
    """
    try:
        timeout = max(1, min(int(timeout), MAX_TIMEOUT))
        cwd_p = _expand(cwd)
        if not Path(cwd_p).is_dir():
            return f"[error: cwd does not exist or is not a directory: {cwd_p}]"
        proc = subprocess.run(
            ["bash", "-c", command],
            cwd=cwd_p,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_clean_env(),
        )
        out = proc.stdout or ""
        err = proc.stderr or ""
        body = ""
        if out:
            body += out
        if err:
            if body and not body.endswith("\n"):
                body += "\n"
            body += "[stderr]\n" + err
        header = f"[exit={proc.returncode}] cwd={cwd_p}\n"
        return _truncate(header + body)
    except subprocess.TimeoutExpired as e:
        partial = (e.stdout or "") + (e.stderr or "")
        return _truncate(f"[exit=124 TIMEOUT after {timeout}s]\n" + partial)
    except Exception as e:
        return f"[error: {type(e).__name__}: {e}]"


# =====================================================================
# 6. python_eval
# =====================================================================
@tool
def python_eval(code: str, timeout: int = DEFAULT_TIMEOUT) -> str:
    """Run a Python 3 snippet in a fresh subprocess and capture its output.

    Best for: data inspection (e.g. `pd.read_parquet(...).head()`), quick
    arithmetic, JSON manipulation, anything that's awkward in shell.

    水声科研场景的典型用法（PRIMARY USE CASES）：
      - 信号处理数学：用 numpy / scipy 算 FFT / STFT / 互相关 / 自相关 / SNR
      - 阵列处理：用 numpy 写常规波束形成 (CBF)、最小方差无失真响应 (MVDR)、
        匹配场处理 (MFP)、波达方向 (DOA) 估计的小算例
      - 读 .npy / .mat / .wav 数据：np.load / scipy.io.loadmat / scipy.io.wavfile.read
      - 解析 GraphRAG 索引产物：pd.read_parquet 看 entities / relationships / community_reports
      - 查参数表 / 算 dB → 线性、计算波长 λ=c/f、绘制声速剖面
      - 画图保存到文件（matplotlib，savefig 到 /tmp/xxx.png 然后用 ls 确认）

    The snippet runs with the same Python interpreter as the agent
    (so pandas, graphrag, numpy 等是可 import 的)。It executes in a NEW process
    each call — no state is carried over between calls.

    Args:
        code: Python source. The script's stdout is what gets returned;
              wrap final values in print() if you want to see them.
        timeout: Seconds (default 120, max 600).

    Returns:
        Combined stdout+stderr prefixed with [exit=N], truncated to 16KB.
    """
    try:
        timeout = max(1, min(int(timeout), MAX_TIMEOUT))
        # 写到临时文件再执行（避免长 code 经过 -c 的 quoting 问题）
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            tmp_path = tf.name
        try:
            proc = subprocess.run(
                [sys.executable, tmp_path],
                cwd=DEFAULT_CWD,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=_clean_env(),
            )
            out = proc.stdout or ""
            err = proc.stderr or ""
            body = out
            if err:
                if body and not body.endswith("\n"):
                    body += "\n"
                body += "[stderr]\n" + err
            header = f"[exit={proc.returncode}] python={sys.executable}\n"
            return _truncate(header + body)
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    except subprocess.TimeoutExpired as e:
        partial = (e.stdout or "") + (e.stderr or "")
        return _truncate(f"[exit=124 TIMEOUT after {timeout}s]\n" + partial)
    except Exception as e:
        return f"[error: {type(e).__name__}: {e}\n{traceback.format_exc()}]"


# =====================================================================
# 集合导出
# =====================================================================
GENERIC_TOOLS = [
    list_directory,
    read_file,
    write_file,
    edit_file,
    run_shell,
    python_eval,
]
