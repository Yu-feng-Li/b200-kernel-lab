"""Verify the public working tree with only the manifest of offline artifacts."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import quote, unquote, urlsplit
from urllib.request import urlopen

import uvicorn


ROOT = Path(__file__).resolve().parents[1]


def check_links(root):
    for page in root.rglob("*.md"):
        for match in re.finditer(r"\]\(([^\s)]+)\)|^\[[^\]]+\]:\s*(\S+)", page.read_text(), re.M):
            url = urlsplit(match[1] or match[2])
            if url.scheme or url.netloc:
                continue
            dest = (page.parent / unquote(url.path)).resolve() if url.path else page
            if not dest.is_relative_to(root) or not dest.exists():
                raise ValueError(f"{page.relative_to(root)}: missing {url.path}")
            if url.fragment and dest.suffix == ".md":
                headings = re.findall(r"^#{1,6}\s+(.+)$", dest.read_text(), re.M)
                anchors = {re.sub(r"[^\w -]", "", text.lower()).replace(" ", "-") for text in headings}
                if unquote(url.fragment) not in anchors:
                    raise ValueError(f"{page}: missing heading {url.fragment}")


def check_api(root):
    from dashboard import server

    server.ARTIFACTS = root / "artifacts"
    config = uvicorn.Config(server.app, host="127.0.0.1", port=0, log_level="error")
    with config.bind_socket() as sock:
        worker = uvicorn.Server(config)
        thread = threading.Thread(target=worker.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{sock.getsockname()[1]}/api/runs"

            def get(url):
                with urlopen(url, timeout=15) as response:
                    assert response.status == 200
                    return json.load(response)

            deadline = time.monotonic() + 10
            while not worker.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Local dashboard failed to start")
                time.sleep(.02)
            runs = get(base)
            covered = set()
            for record in runs:
                if record["accepted_scenes"]:
                    detail = get(f"{base}/{record['id']}")
                    assert detail["plan"]["id"] == record["id"] and detail["bench_metrics"]
                for scene in record["accepted_scenes"]:
                    case = next(c for c in record["cases"] if c.get("selector", c["id"].split("_")[0]) == scene)
                    data = get(f"{base}/{record['id']}?scenario={quote(case['id'])}")
                    assert any(g["scenario"]["id"] == case["id"] and g["implementations"] for g in data["bench_metrics"]), scene
                    covered.add(scene)
                if "iket" in record["views"] or "ncu" in record["views"]:
                    for case, views in record["case_views"].items():
                        data = get(f"{base}/{record['id']}?scenario={quote(case)}")
                        if "iket" in views:
                            assert data["iket_stats"], record["id"]
                        if "ncu" in views:
                            assert data["ncu_metrics"] or data["ncu_summary"], record["id"]
                        if "iket_preview.json" in data["files"]:
                            trace = get(f"{base}/{record['id']}/timeline")
                            assert len(trace["ctas"]) == 1 and trace["spans"]
            expected = set("G1 G2 G3 G4 G5 G6 G7 D1 D8 D32 D64 H4 H48 H96 A4 A4_long A3_fp8 A3_long A3_layer_fp8".split())
            assert covered == expected, expected ^ covered
            print(f"HTTP 200 with matched measurements for {len(covered)} frozen scenes")
        finally:
            worker.should_exit = True
            thread.join(10)


def main():
    public = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                                     cwd=ROOT).decode().split("\0")
    evidence = (ROOT / "docs/release-artifacts.txt").read_text().splitlines()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        paths = [p for p in public if p and not p.startswith("artifacts/") and (ROOT / p).is_file()]
        for path in evidence:
            p = Path(path)
            assert p.parts[0] == "artifacts" and p.suffix in {".md", ".svg", ".json"}
            assert not {"binaries", "container_logs"}.intersection(p.parts) and p.name != "iket.trace.json"
        for path in paths + evidence:
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / path, dest)
        check_links(root)
        for args in (["-m", "unittest", "discover", "-s", "tests", "-v"],
                     ["scripts/build_readme_tables.py", "--check"], ["scripts/report_nvfp4.py", "--check-warm"]):
            subprocess.run([sys.executable, *args], cwd=root, check=True)
        for js in (root / "dashboard/static").glob("*.js"):
            subprocess.run(["node", "--check", str(js)], check=True)
        sys.path.insert(0, str(root))
        check_api(root)


if __name__ == "__main__":
    main()
