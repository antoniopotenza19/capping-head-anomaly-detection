"""Read-only entrypoint for the sealed run; no analysis stages are exposed."""

import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    complete = json.loads((OUT / "COMPLETE.json").read_text())
    for name, expected in complete["artifacts"].items():
        assert sha(OUT / name) == expected, name
    freeze = json.loads((OUT / "FREEZE.json").read_text())
    for group in ("inputs", "code", "protected"):
        for name, expected in freeze[group].items():
            assert sha(name) == expected, name
    print(complete["status"] + " — READ-ONLY VERIFY PASS", flush=True)


if __name__ == "__main__":
    main()
