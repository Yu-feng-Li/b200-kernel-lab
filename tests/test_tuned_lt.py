import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from lab import save_json
from scripts.report_nvfp4 import tuned_errors

from lab import scenarios
from local_analysis.calc_metrics import paired_interval, screen_winners, summarize
from run import parser


class TunedLtTest(unittest.TestCase):
    def test_core_shapes(self):
        cases = scenarios("gemm", "G1,G2,G3,G4,G6")
        self.assertEqual([(c["N"], c["K"]) for c in cases],
                         [(5120, 2304), (5120, 576), (4608, 5120), (64 * 512, 1280), (1280, 5120)])

    def test_q_expansion_is_specialized_only_at_rank_1280(self):
        from lab.gemm_policy import dense_nvfp4_policy
        g4 = dense_nvfp4_policy(2048, 32768, 1280)
        self.assertEqual((g4["writeback_n"], g4["k_unroll"]), (32, 5))
        self.assertFalse(g4.get("pipelined_store", False))
        self.assertEqual(dense_nvfp4_policy(2048, 32768, 1536)["writeback_n"], 64)

    def test_screen_preserves_failed_ranks_and_short_lists(self):
        rows = [dict(rank=1, reason="unsupported"), dict(rank=8, samples_us=[3, 4, 3]),
                dict(rank=9, samples_us=[2, 5, 2])]
        result = screen_winners(rows)
        self.assertIsNone(result["1"])
        self.assertEqual(result["8"]["rank"], 8)
        self.assertEqual(result["32"], dict(rank=9, median_us=2))
        self.assertEqual(rows[0]["reason"], "unsupported")

    def test_bootstrap_keeps_rounds_paired(self):
        def timed(samples):
            return dict(timing_modes=dict(warm_graph_paired=dict(
                samples_us=samples, protocol="paired_steady_v3", launches_per_sample=32)))
        x, y = timed([1, 3, 7]), timed([2, 6, 14])
        self.assertEqual(paired_interval(x, y)["ci95"], [2, 2])
        self.assertIsNone(paired_interval(x, timed([2, 6])))
        self.assertIsNone(paired_interval(x, {}))

    def test_gate_reports_missing_pair_and_profiles(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = scenarios("gemm", "G4")
            ids = [cases[0]["id"]]
            save_json(root / "plan.json", dict(tune_lt=True, scenarios=cases, kernel="dense",
                                              ncu_after=ids, iket_after=ids, benchmark_policy=dict(samples=25)))
            save_json(root / "status.json", dict(state="passed"))
            save_json(root / "bench_metrics.json", [dict(scenario=cases[0], implementations=[])])
            errors = tuned_errors(root)
            self.assertEqual(len(errors), 4)
            self.assertTrue(any("NCU" in e for e in errors))
            self.assertTrue(any("IKET" in e for e in errors))

    def test_primary_speedup_uses_matched_graph_rounds(self):
        def row(name, kind, us):
            return dict(name=name, kind=kind, dtype="nvfp4", samples_us=[10, 10],
                        timing_modes={"warm_graph_paired": dict(samples_us=[us, us],
                                      launches_per_sample=2, protocol="paired_steady_v3")})
        primary = row("new", "研发", 4)
        old = row("old", "对照实现", 5)
        lib = row("cuBLASLt NVFP4", "闭源库", 6)
        lib.update(screen=[dict(rank=1, samples_us=[7, 7])], heuristic_rank=1)
        summarize([dict(scenario=scenarios("gemm", "G5")[0], implementations=[primary, old, lib])])
        self.assertEqual(primary["paired_vs_candidates"]["old"]["speedup"], 1.25)
        self.assertEqual(primary["paired_vs_tuned"]["speedup"], 1.5)

    def test_sample_count(self):
        args = ["bench", "--op", "gemm", "--scenario", "G5"]
        self.assertEqual(parser().parse_args(args).samples, 25)
        self.assertEqual(parser().parse_args(args + ["--samples", "101"]).samples, 101)

    def test_batched_capture(self):
        args = parser().parse_args("bench --op gemm --format nvfp4 --scenario G3,G4 --timing graph "
                                   "--tune-lt --ncu-after G3,G4 --iket-after G4".split())
        self.assertTrue(args.tune_lt)
        self.assertEqual(args.iket_after, "G4")
