import ast
import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location(
    "sql_continuation", Path(__file__).with_name("resume_sql_alias.py")
)
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


def test_all_frozen_summary_queries_parse_and_standby_counts_are_local():
    tree = ast.parse(Path(__file__).with_name("evaluate.py").read_text())
    analysis = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "analyze")
    assignment = next(
        n
        for n in analysis.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "queries" for t in n.targets)
    )
    queries = ast.literal_eval(assignment.value)
    con = s.connect()
    daily = pd.DataFrame(
        {
            "machine": ["M0"],
            "day": ["20250830"],
            "head": ["H01"],
            "rows": [2],
            "decidable": [2],
            "alerts": [1],
            "outside_core": [1],
        }
    )
    counts = pd.DataFrame(
        {
            "machine": ["M0"] * 3,
            "day": ["20250830"] * 3,
            "head": ["H01", "H17", "H18"],
            "flag": ["FLAG1"] * 3,
            "status_norm": [0, 2, 8],
            "readings": [1, 1, 1],
            "scored": [1, 1, 1],
            "decidable": [1, 1, 1],
            "alerts": [0, 1, 1],
        }
    )
    con.register("daily", daily)
    con.register("counts", counts)
    con.execute(
        s.quote_mode(
            "CREATE VIEW modecounts AS SELECT *, 'WITH_STANDBY' mode FROM counts "
            "UNION ALL SELECT *, 'WITHOUT_STANDBY' mode FROM counts WHERE status_norm<>2"
        )
    )
    for sql in queries.values():
        con.execute(s.quote_mode(sql)).df()
    result = con.execute(s.quote_mode(queries["flag1_modes"])).df().set_index("mode")
    assert result.loc["WITH_STANDBY", "eligible"] == 3
    assert result.loc["WITHOUT_STANDBY", "eligible"] == 2
    assert result.ok_decidable.nunique() == 1
    con.close()


def test_identifier_only_quoting_is_idempotent():
    query = "SELECT machine, mode FROM modecounts WHERE mode='WITHOUT_STANDBY'"
    fixed = s.quote_mode(query)
    assert "modecounts" in fixed and "'WITHOUT_STANDBY'" in fixed
    assert s.quote_mode(fixed) == fixed
