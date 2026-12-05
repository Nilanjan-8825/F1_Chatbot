"""
Hardened AST validator & isolated subprocess runner for LLM-generated Pandas queries.

Prevents Remote Code Execution (RCE), Python object-hierarchy escapes, filesystem I/O,
network calls, secret exfiltration, and CPU infinite loops.
"""

import ast
import json
import logging
import os
# Isolated worker invoked with fixed argv and shell=False
import subprocess  # nosec B404
import sys
import tempfile
from typing import Set, Tuple

import pandas as pd

logger = logging.getLogger("f1.sandbox")

MAX_CODE_CHARS = 3000
MAX_AST_NODES = 300
DEFAULT_TIMEOUT_SEC = 5.0

FORBIDDEN_NAMES: Set[str] = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "type",
    "object",
    "super",
    "breakpoint",
    "help",
    "exit",
    "quit",
    "memoryview",
    "bytearray",
    "classmethod",
    "staticmethod",
    "property",
}

FORBIDDEN_ATTRS: Set[str] = {
    # Dynamic code evaluation
    "eval",
    "query",
    # Pandas / NumPy filesystem, SQL, network, and clipboard I/O
    "to_csv",
    "to_excel",
    "to_json",
    "to_html",
    "to_sql",
    "to_pickle",
    "to_parquet",
    "to_feather",
    "to_hdf",
    "to_clipboard",
    "to_orc",
    "to_stata",
    "to_gbq",
    "to_xml",
    "to_markdown",
    "to_latex",
    "read_csv",
    "read_excel",
    "read_json",
    "read_html",
    "read_sql",
    "read_sql_query",
    "read_sql_table",
    "read_pickle",
    "read_parquet",
    "read_table",
    "read_fwf",
    "read_gbq",
    "read_xml",
    "read_orc",
    "read_feather",
    "read_spss",
    "read_sas",
    "read_stata",
    "read_clipboard",
    "load",
    "loads",
    "save",
    "savez",
    "savez_compressed",
    "savetxt",
    "loadtxt",
    "genfromtxt",
    "fromfile",
    "tofile",
    "memmap",
    # OS / Low-level hooks
    "system",
    "popen",
    "ctypes",
}

DISALLOWED_AST_TYPES = tuple(
    t
    for t in (
        ast.Import,
        ast.ImportFrom,
        ast.Global,
        ast.Nonlocal,
        ast.AsyncFunctionDef,
        ast.AsyncFor,
        ast.AsyncWith,
        ast.Await,
        ast.Yield,
        ast.YieldFrom,
        ast.With,
        ast.Raise,
        ast.Delete,
        ast.ClassDef,
        ast.While,
        ast.Try,
        getattr(ast, "TryStar", None),
    )
    if t is not None
)

# Minimal OS runtime environment keys safe to pass to child Python interpreter
_SAFE_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "VIRTUAL_ENV",
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "LANG",
    "LC_ALL",
)


class SandboxSecurityError(ValueError):
    """Raised when generated Python code violates the AST security policy."""


def validate_pandas_ast(code: str) -> None:
    """Validate that `code` contains only safe Pandas/NumPy data expressions."""
    if not code or not code.strip():
        raise SandboxSecurityError("Empty code block.")
    if len(code) > MAX_CODE_CHARS:
        raise SandboxSecurityError(f"Code exceeds {MAX_CODE_CHARS} character limit.")

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"SyntaxError: {exc}") from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise SandboxSecurityError(f"Code complexity ({len(nodes)} AST nodes) exceeds limit.")

    for node in nodes:
        if isinstance(node, DISALLOWED_AST_TYPES):
            raise SandboxSecurityError(f"Disallowed Python construct: {type(node).__name__}")

        if isinstance(node, ast.Name):
            if node.id != "_" and node.id.startswith("_"):
                raise SandboxSecurityError(f"Disallowed private/dunder identifier: {node.id}")
            if node.id in FORBIDDEN_NAMES:
                raise SandboxSecurityError(f"Disallowed builtin reference: {node.id}")

        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxSecurityError(f"Disallowed private/dunder attribute: .{node.attr}")
            if node.attr in FORBIDDEN_ATTRS:
                raise SandboxSecurityError(f"Disallowed I/O or eval method: .{node.attr}")

        elif isinstance(node, ast.arg):
            if node.arg != "_" and node.arg.startswith("_"):
                raise SandboxSecurityError(f"Disallowed private parameter name: {node.arg}")


def _build_scrubbed_env() -> dict:
    """Create a secret-free environment dictionary for the worker subprocess."""
    env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
        "PYTHONNOUSERSITE": "1",
    }
    for key in _SAFE_ENV_KEYS:
        val = os.environ.get(key)
        if val:
            env[key] = val
    return env


def execute_sandboxed_pandas(
    code: str,
    df: pd.DataFrame,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> Tuple[bool, str]:
    """
    Validate AST and execute `code` against `df` inside an isolated, secret-free
    subprocess with a hard wall-clock timeout.
    """
    try:
        validate_pandas_ast(code)
    except SandboxSecurityError as sec_err:
        logger.warning("Blocked unsafe generated Python snippet: %s", sec_err)
        return False, f"SecurityPolicyError: {sec_err}"
    except ValueError as syn_err:
        return False, str(syn_err)

    worker_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sandbox_worker.py")
    tmp_fd, tmp_pkl_path = tempfile.mkstemp(prefix="f1_df_", suffix=".pkl")
    os.close(tmp_fd)

    try:
        df.to_pickle(tmp_pkl_path)
        # Fixed Python interpreter + internal worker path, shell=False, scrubbed env
        proc = subprocess.run(  # nosec B603
            [sys.executable, worker_path, tmp_pkl_path],
            input=code,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=timeout_sec,
            env=_build_scrubbed_env(),
            cwd=tempfile.gettempdir(),
        )
        raw_out = (proc.stdout or "").strip()
        if not raw_out:
            stderr_tail = (proc.stderr or "").strip().splitlines()[-1:]
            err_hint = stderr_tail[0][:160] if stderr_tail else f"exit code {proc.returncode}"
            return False, f"SandboxExecutionError: {err_hint}"

        payload = json.loads(raw_out)
        return bool(payload.get("ok")), str(payload.get("output", ""))[:5000]

    except subprocess.TimeoutExpired:
        logger.warning("Sandboxed pandas query timed out after %.1fs", timeout_sec)
        return False, f"TimeoutError: Query exceeded {timeout_sec:.1f}s time limit. Use vectorized pandas operations."
    except Exception as exc:
        logger.error("Sandbox runner error: %s", exc)
        return False, f"SandboxError: {type(exc).__name__}"
    finally:
        try:
            if os.path.exists(tmp_pkl_path):
                os.unlink(tmp_pkl_path)
        except OSError:
            pass
