import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dashboard import server


class DashboardArtifactsTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        artifact_root = patch.object(server, "ARTIFACTS", root)
        artifact_root.start()
        self.addCleanup(artifact_root.stop)
        self.run_id = "20261124T000000Z_gemm_gemm_v4_aabbccdd"
        self.folder = root / self.run_id
        self.folder.mkdir()
        self.case = dict(id="G5_fp4_peak_stress", M=8192, N=8192, K=16384, dtype="mxfp4")
        self.write("plan.json", dict(id=self.run_id, command="bench", op="gemm",
                                     kernel="kernels/gemm/gemm_v4.py", scenarios=[self.case]))

    def write(self, name, value):
        (self.folder / name).write_text(json.dumps(value))

    def test_raw_benchmark_is_visible_without_regenerating_files(self):
        self.write("bench.json", [dict(scenario=self.case, implementations=[
            dict(name="gemm_v4", kind="研发", dtype="mxfp4", samples_us=[350, 360, 370]),
        ], skipped=[])])
        self.assertEqual(server.runs()[0]["views"], ["bench"])
        result = server.run(self.run_id)
        row = result["bench_metrics"][0]["implementations"][0]
        self.assertEqual(row["median_us"], 360)
        self.assertFalse((self.folder / "bench_metrics.json").exists())
        self.assertIn("bench.json", result["files"])

    def test_partial_batch_preserves_usable_summaries(self):
        self.write("status.json", {"state": "failed"})
        (self.folder / "ncu_metrics.json").write_text("{")
        result = server.run(self.run_id)
        self.assertEqual(result["status"]["state"], "failed")
        self.assertEqual(result["unreadable"], ["ncu_metrics.json"])

    def test_archived_summary_is_available_without_a_status_file(self):
        self.assertEqual(server.runs()[0]["state"], "running")
        self.write("bench_metrics.json", [dict(scenario=self.case, implementations=[])])
        record = server.runs()[0]
        self.assertEqual(record["state"], "archived")
        self.assertEqual(record["views"], ["bench"])
        self.assertEqual(record["planned_views"], [])

    def test_preview_keeps_same_cta_and_exact_relative_nanoseconds(self):
        origin = 1_800_000_000_000_000_000

        def interval(start, end, location, phase):
            return {"startTs": origin + start, "endTs": origin + end,
                    "warpLocIdxs": [location], "rangeNameIdx": phase}

        self.write("iket.trace.json", {
            "locationTable": [{"ctaId": [0, 0, 0], "warpId": 1}, {"ctaId": [1, 0, 0], "warpId": 2}],
            "stringTable": ["wait_ab_empty", "tma_issue"],
            "launches": [{"ranges": [interval(5, 9, 0, 1), interval(2, 3, 1, 0), interval(4, 5, 0, 0)]}],
        })
        result = server.timeline(self.run_id)
        self.assertEqual(result["cta"], [0, 0, 0])
        self.assertEqual(result["duration_ns"], 5)
        self.assertEqual([(span["start_ns"], span["end_ns"]) for span in result["spans"]], [(0, 1), (1, 5)])
        self.assertFalse(result["truncated"])
