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

    def test_nested_profiles_are_scoped_to_planned_cases(self):
        from fastapi import HTTPException
        key = self.case["id"]
        plan = server.read_json(self.folder / "plan.json")
        plan["scenarios"].append(dict(self.case, id="another"))
        self.write("plan.json", plan)
        profile = self.folder / "profiles" / key
        profile.mkdir(parents=True)
        (profile / "ncu_metrics.json").write_text('{"actions": [], "source":"report.ncu-rep"}')
        (profile / "report.ncu-rep").write_bytes(b"report")
        index = server.runs()[0]
        self.assertIn("ncu", index["case_views"][key])
        self.assertNotIn("ncu", index["case_views"]["another"])
        detail = server.run(self.run_id, key)
        self.assertEqual(detail["ncu_metrics"]["source"], "report.ncu-rep")
        filename = f"profiles/{key}/report.ncu-rep"
        self.assertIn(filename, detail["files"])
        self.assertEqual(server.artifact(self.run_id, filename).path, profile / "report.ncu-rep")
        self.assertIsNone(server.run(self.run_id, "another")["ncu_metrics"])
        with self.assertRaises(HTTPException):
            server.artifact(self.run_id, "profiles/../plan.json")
        with self.assertRaises(HTTPException):
            server.run(self.run_id, "../unknown")

    def test_complete_multi_cta_ranges_and_launch_identity(self):
        from fastapi import HTTPException
        spans = [dict(startTs=i, endTs=i+1, warpLocIdxs=[0], rangeNameIdx=0) for i in range(601)]
        self.write("iket.trace.json", dict(
            locationTable=[dict(ctaId=[0,0,0],warpId=4),dict(ctaId=[1,0,0],warpId=5)],
            stringTable=["mma_issue"], launches=[dict(ranges=spans+[dict(spans[0],warpLocIdxs=[1])]),
                                                  dict(ranges=[dict(spans[0],endTs=900)])]))
        result = server.timeline(self.run_id)
        self.assertEqual(len(result["spans"]), 601)
        self.assertEqual(len(result["ctas"]), 3)
        self.assertEqual(result["landmarks"]["tail"]["launch"], 1)
        self.assertEqual(server.timeline(self.run_id, "1,0,0")["spans"][0]["warp"], 5)
        self.assertEqual(server.timeline(self.run_id, "0,0,0", 1)["duration_ns"], 900)
        with self.assertRaises(HTTPException):
            server.timeline(self.run_id, "2,0,0")

    def test_nested_iket_without_ncu(self):
        from fastapi import HTTPException
        key = self.case["id"]
        profile = self.folder / "profiles" / key
        profile.mkdir(parents=True)
        compact = {"cta": [0, 0, 0], "launch": 0, "spans": []}
        (profile / "iket_stats.json").write_text('{"source":"iket.pftrace"}')
        (profile / "iket_preview.json").write_text(json.dumps(compact))
        self.assertEqual(server.runs()[0]["case_views"][key], ["iket"])
        detail = server.run(self.run_id, key)
        self.assertEqual(detail["iket_stats"]["source"], "iket.pftrace")
        self.assertIn(f"profiles/{key}/iket_preview.json", detail["files"])
        self.assertEqual(server.timeline(self.run_id, scenario=key), compact)
        with self.assertRaises(HTTPException):
            server.timeline(self.run_id, scenario="../other")

    def test_summary_only_profile_and_compact_trace(self):
        from fastapi import HTTPException
        profile = self.folder / "profiles" / self.case["id"]
        profile.mkdir(parents=True)
        summary = {"launches": [{"name": "main", "duration_ns": 100}]}
        (profile / "ncu_summary.json").write_text(json.dumps(summary))
        compact = {"cta": [1, 0, 0], "launch": 0, "spans": []}
        self.write("iket_preview.json", compact)
        self.assertEqual(set(server.runs()[0]["views"]), {"iket", "ncu"})
        self.assertEqual(server.run(self.run_id, self.case["id"])["ncu_summary"], summary)
        self.assertEqual(server.timeline(self.run_id, "1,0,0"), compact)
        with self.assertRaises(HTTPException):
            server.timeline(self.run_id, "0,0,0")
