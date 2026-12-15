"""Quote reserved SQL alias only. Frozen analysis and scores remain intact."""

import argparse
import importlib.util
import re
from pathlib import Path

ORIGINAL = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "empty_continuation", ORIGINAL / "resume_empty_scores.py"
)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
connect = r.t.duckdb.connect


def quote_mode(sql):
    return re.sub(r'(?<!["\w])mode(?!["\w])', '"mode"', sql)


class QuotedConnection:
    def __init__(self):
        self.connection = connect()

    def execute(self, sql, *args):
        return self.connection.execute(quote_mode(sql), *args)

    def close(self):
        self.connection.close()


def verify():
    r.verify()
    f = r.t.read(ORIGINAL / "SQL_CONTINUATION_FREEZE.json")
    for category in ("code", "evaluation"):
        for p, h in f[category].items():
            assert r.t.digest(p) == h, p


def freeze():
    r.verify()
    assert not (ORIGINAL / "SQL_CONTINUATION_FREEZE.json").exists()
    r.t.dump(
        ORIGINAL / "SQL_CONTINUATION_FREEZE.json",
        {
            "scope": "Quote mode SQL identifier only; no semantic or numeric correction",
            "code": {
                str(ORIGINAL / n): r.t.digest(ORIGINAL / n)
                for n in ("resume_sql_alias.py", "test_sql_alias.py", "SQL_FAILURE.json")
            },
            "evaluation": {
                str(p): r.t.digest(p)
                for p in r.CONTINUED.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts
            },
        },
    )
    print("SQL_CONTINUATION_FROZEN", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "analyze", "validate", "verify"])
    stage = parser.parse_args().stage
    if stage == "freeze":
        freeze()
    elif stage == "verify":
        verify()
        r.run("verify")
    else:
        verify()
        r.t.duckdb.connect = QuotedConnection
        r.run(stage)
