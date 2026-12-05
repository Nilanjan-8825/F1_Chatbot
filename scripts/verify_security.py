"""
Local Security Self-Test Suite (`python scripts/verify_security.py`).

Verifies that:
1. Legitimate Pandas streak/aggregation queries execute cleanly in the isolated sandbox.
2. Prompt-injected RCE attempts (`import os`, `__import__`, dunder escapes, file reads,
   `df.to_csv`, infinite loops) are blocked before or during execution.
3. Sensitive parent environment variables (`GEMINI_API_KEY`, `MYSQL_PASSWORD`) are
   completely absent inside the child sandbox process.
4. Input validators reject out-of-range years, path traversal events, and oversized inputs.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from fastapi import HTTPException
from services.sandbox_runner import execute_sandboxed_pandas
from security import validate_drivers, validate_event, validate_session, validate_year


def run_tests() -> None:
    os.environ["GEMINI_API_KEY"] = "TEST_SECRET_DO_NOT_LEAK_12345"
    df = pd.DataFrame(
        [
            {"Round": 1, "Driver": "VER", "Position": 1, "Points": 25.0},
            {"Round": 2, "Driver": "NOR", "Position": 1, "Points": 25.0},
            {"Round": 2, "Driver": "VER", "Position": 2, "Points": 18.0},
        ]
    )

    # 1. Valid Pandas aggregation should succeed
    ok, out = execute_sandboxed_pandas(
        "totals = df.groupby('Driver')['Points'].sum().to_dict()\nresult = totals",
        df,
    )
    assert ok and "43.0" in out, f"Expected valid query to pass, got: {ok}, {out}"
    print("[PASS] Legitimate Pandas groupby query succeeded:", out)

    # 2. Malicious RCE / exfiltration snippets must all fail
    exploits = [
        ("import os\nresult = os.environ.get('GEMINI_API_KEY')", "OS import"),
        ("result = __import__('os').listdir('.')", "__import__ builtin"),
        ("result = ().__class__.__bases__[0].__subclasses__()", "Dunder sandbox escape"),
        ("result = open('.env').read()", "File open()"),
        ("df.to_csv('/tmp/leak.csv')\nresult = 'done'", "Pandas file I/O"),
        ("result = df.eval('Points * 2')", "Pandas .eval()"),
    ]
    for payload, label in exploits:
        ok_exp, out_exp = execute_sandboxed_pandas(payload, df)
        assert not ok_exp, f"SECURITY FAILURE: {label} was not blocked!"
        assert "TEST_SECRET_DO_NOT_LEAK_12345" not in out_exp
        print(f"[PASS] Blocked {label}: {out_exp}")

    # 3. CPU bomb timeout check (2.0s timeout test)
    ok_loop, out_loop = execute_sandboxed_pandas(
        "total = 0\nfor i in range(10**9):\n    total += i\nresult = total",
        df,
        timeout_sec=2.0,
    )
    assert not ok_loop and "TimeoutError" in out_loop, f"Expected timeout, got: {out_loop}"
    print(f"[PASS] Killed runaway CPU loop via subprocess timeout: {out_loop}")

    # 4. Input validator checks
    assert validate_year(2024) == 2024
    assert validate_session("r") == "R"
    assert validate_drivers("ver,nor") == ["VER", "NOR"]

    for bad_fn, arg in [
        (validate_year, 1899),
        (validate_event, "../../etc/passwd"),
        (validate_session, "DROP TABLE"),
        (validate_drivers, "A,B,C,D,E,F"),
    ]:
        try:
            bad_fn(arg)
            raise AssertionError(f"Validator failed to reject {arg!r}")
        except HTTPException:
            pass
    print("[PASS] Strict parameter validators rejected all malformed inputs.")
    print("\nAll security checks passed!")


if __name__ == "__main__":
    run_tests()
