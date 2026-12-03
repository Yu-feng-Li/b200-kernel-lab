"""Serialization and scenario loading shared by the client and worker."""

import json
from itertools import product
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
NCU_REPORTS = ("report.ncu-rep", "report.ncu-repz")


def ncu_report_path(folder):
    return next((folder / name for name in NCU_REPORTS if (folder / name).is_file()), None)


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
    config = tomllib.loads(path.read_text())
    cases = config["scenario"]
    if selector == "all":
        return cases
    if "," in selector:
        ordered = [scenarios(op, part.strip()) for part in selector.split(",")]
        if any(len(group) != 1 for group in ordered):
            raise ValueError("逗号列表必须使用具体场景编号")
        return list({group[0]["id"]: group[0] for group in ordered}.values())
    for sweep in config.get("sweep", ()):
        if selector == sweep["id"] or selector.startswith(sweep["id"] + "_"):
            base = scenarios(op, sweep["base"])[0]
            key = sweep["id"]
            variants = [
                dict(base, id=f"{key}_B{batch}_K{length}", B=batch, S_kv=length, sweep=key)
                for batch, length in product(sweep["B"], sweep["S_kv"])
            ]
            if selector == key:
                return variants
            matches = [case for case in variants if case["id"] == selector]
            if matches:
                return matches
    matches = [
        case for case in cases if selector in (case["id"], case.get("selector", case["id"].split("_", 1)[0]))
        or selector in case.get("aliases", ())
    ]
    if len(matches) != 1:
        raise ValueError(
            f"未知场景 {selector}，可使用 " + ", ".join(c["id"] for c in cases)
        )
    return matches
