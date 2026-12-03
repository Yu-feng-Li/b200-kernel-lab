import json
import tempfile
import unittest
from pathlib import Path
from scripts.report_nvfp4 import warm_graph_errors


class WarmGraphGateTest(unittest.TestCase):
    def test_both_protocols_and_holdouts_are_required(self):
        keys = "G1 G2 G3 G4 G5 G6 D1 D8 D32 D64 H4 H48 H96".split()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "plan.json").write_text(json.dumps({"kernel": "gemm_v7"}))
            groups = []
            for key in keys:
                rows = []
                for name in ("gemm_v7", "cuBLASLt NVFP4"):
                    rows.append({"name": name, "dtype": "nvfp4", "timing_modes": {
                        "warm_graph": {"protocol": "serial_v1", "median_us": 4.0},
                        "warm_graph_paired": {"protocol": "paired_primed_v2", "median_us": 4.0,
                                              "launches_per_sample": 32}}})
                groups.append({"scenario": {"id": key, "dtype": "nvfp4"}, "implementations": rows})

            def check():
                (folder / "bench_metrics.json").write_text(json.dumps(groups))
                return warm_graph_errors(folder)

            self.assertEqual(check(), [])
            groups[2]["implementations"][0]["timing_modes"]["warm_graph"]["median_us"] = 4.2
            groups[1]["implementations"][0]["timing_modes"]["warm_graph_paired"]["launches_per_sample"] = 31
            for row in groups[3]["implementations"]:
                row["timing_modes"]["warm_graph_paired"].update(protocol="paired_steady_v3", warmup_ms=199.9)
            groups.pop()
            errors = check()
            self.assertEqual({error.split()[0].rstrip(":") for error in errors}, {"G2", "G3", "G4", "H96"})
