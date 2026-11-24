"""Serialization and scenario loading shared by the client and worker."""

import json
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def scenarios(op, selector):
    path = ROOT / "configs" / f"{op}_scenarios.toml"
    cases = tomllib.loads(path.read_text())["scenario"]
    if selector == "all":
        return cases
    matches = [
        case for case in cases if selector in (case["id"], case["id"].split("_", 1)[0])
    ]
    if len(matches) != 1:
        raise ValueError(
            f"未知场景 {selector}，可使用 " + ", ".join(c["id"] for c in cases)
        )
    return matches
