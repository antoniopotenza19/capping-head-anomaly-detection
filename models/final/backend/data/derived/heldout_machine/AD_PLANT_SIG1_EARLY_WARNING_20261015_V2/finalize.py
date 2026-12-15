"""Seal this new descriptive run after validation, retaining delivery limitations."""
import hashlib
import importlib.util
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent
assert not (OUT/"COMPLETE.json").exists(), "Closed run: verify only"
spec=importlib.util.spec_from_file_location("audit",OUT/"run.py")
run=importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
run.integrity()
assert run.read(OUT/"VALIDATION.json")["status"]=="PASS"
assert run.read(OUT/"INDEPENDENT_AUDIT.json")["status"]=="PASS"
assert run.read(OUT/"HTML_QA.json")["structure"]["ok"]
state={"status":"COMPLETE_DESCRIPTIVE_ONLY","operational_adoption":False,"thesis_unchanged":True,
       "validation":"PASS_NUMERICAL_AND_INDEPENDENT_LABEL_REPLAY", "tests":"3 passed",
       "charts":"6 PNG visually inspected, 13 native report charts and static SVGs extracted",
       "delivery":"PORTABLE_PREVIEW_ONLY_FULL_READER_QA_HORIZONTAL_OVERFLOW", "no_new_fit":True,
       "outcome":"NO_GENERAL_EARLY_WARNING_ESTABLISHED; M0_ASSOCIATION_REQUIRES_FOLLOWUP"}
run.dump(OUT/"STATUS.json",state)
outputs={str(p.relative_to(OUT)).replace("\\","/"):run.sha(p) for p in sorted(OUT.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.name!="COMPLETE.json"}
run.dump(OUT/"COMPLETE.json",dict(**state,freeze_sha256=run.sha(OUT/"FREEZE.json"),outputs=outputs))
print(json.dumps({"status":state["status"],"outputs":len(outputs),"protected_documents_unchanged":True}))
