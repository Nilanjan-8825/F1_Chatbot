"""
Isolated subprocess worker for executing AST-validated Pandas snippets.

Runs in a separate OS process with a scrubbed environment (zero API keys, zero DB
credentials, zero cloud tokens), unlinks its temporary DataFrame file before executing
user-derived code, and restricts Python builtins to pure data/math primitives.
"""

import ast
import io
import json
import os
import sys
from contextlib import redirect_stdout
from typing import Any, Dict

import numpy as np
import pandas as pd

SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
    "Exception": Exception,
    "ValueError": ValueError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError,
}


def _emit_json(ok: bool, output: str) -> None:
    sys.__stdout__.write(json.dumps({"ok": ok, "output": output[:5000]}))
    sys.__stdout__.flush()


def main() -> None:
    if len(sys.argv) < 2:
        _emit_json(False, "WorkerError: Missing DataFrame input path.")
        return

    pkl_path = sys.argv[1]
    try:
        # Trusted parent-written temp DataFrame, unlinked immediately before exec
        df = pd.read_pickle(pkl_path)  # nosec B301
    except Exception as exc:
        _emit_json(False, f"WorkerLoadError: {type(exc).__name__}")
        return
    finally:
        # Delete temporary DataFrame file before executing any LLM-generated code
        try:
            if os.path.exists(pkl_path):
                os.unlink(pkl_path)
        except OSError:
            pass

    code = sys.stdin.read()
    if not code or not code.strip():
        _emit_json(False, "Empty code snippet.")
        return

    shared_ns: Dict[str, Any] = {
        "__builtins__": SAFE_BUILTINS,
        "df": df,
        "pd": pd,
        "np": np,
    }
    stdout_buf = io.StringIO()

    try:
        tree = ast.parse(code, mode="exec")
        if not tree.body:
            _emit_json(False, "Empty code snippet.")
            return

        with redirect_stdout(stdout_buf):
            if isinstance(tree.body[-1], ast.Expr):
                if len(tree.body) > 1:
                    prefix_mod = ast.Module(body=tree.body[:-1], type_ignores=[])
                    # AST-validated expression with SAFE_BUILTINS in secret-free child process
                    exec(compile(prefix_mod, "<pandas_sandbox>", "exec"), shared_ns, shared_ns)  # nosec
                last_expr = ast.Expression(body=tree.body[-1].value)
                last_val = eval(compile(last_expr, "<pandas_sandbox>", "eval"), shared_ns, shared_ns)  # nosec B307
            else:
                exec(compile(tree, "<pandas_sandbox>", "exec"), shared_ns, shared_ns)  # nosec
                last_val = shared_ns.get("result")

        val = shared_ns.get("result", last_val)
        printed = stdout_buf.getvalue().strip()

        if isinstance(val, pd.DataFrame):
            out_str = val.head(30).to_string(index=False)
        elif isinstance(val, pd.Series):
            out_str = val.head(30).to_string()
        elif val is not None:
            out_str = str(val)
        else:
            out_str = printed

        if printed and out_str != printed:
            out_str = f"{printed}\n{out_str}".strip()

        if not out_str:
            _emit_json(
                False,
                "Code ran without error but produced no output. Assign the final answer to `result`.",
            )
            return

        _emit_json(True, out_str)
    except Exception as exc:
        _emit_json(False, f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
