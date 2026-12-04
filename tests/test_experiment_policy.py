import unittest
from unittest.mock import Mock, patch

from lab import scenarios
from local_analysis.calc_metrics import latency_statistics
from modal_runner.timing import MAX_SLOTS, TARGET_US, hardware_sample, measure_warm_graphs, slot_count
from run import parser
from lab.gemm_policy import expert_tile_ends, initial_gemm_policy


class ExperimentPolicyTest(unittest.TestCase):
    def test_grouped_tile_ends(self):
        case = scenarios("gemm", "G7")[0]
        self.assertEqual(sum(case["M_list"]), case["M"])
        self.assertEqual(expert_tile_ends((8, 129, 16), 512, tile_m=128, tile_n=128), (4, 12, 16))

    def test_gemm_shape_dispatch(self):
        self.assertEqual(initial_gemm_policy(scenarios("gemm", "G1")[0])["cluster"], (1, 1))
        self.assertEqual(initial_gemm_policy(scenarios("gemm", "G6")[0])["splits"], 8)
        self.assertEqual(initial_gemm_policy(scenarios("gemm", "G5")[0])["swizzle_size"], 4)
        self.assertEqual(initial_gemm_policy(scenarios("gemm", "G4")[0])["tile"], (256, 256))

    def test_batch_scenarios_preserve_order(self):
        cases = scenarios("gemm", "G2, G1, G2")
        self.assertEqual([case["id"].split("_")[0] for case in cases], ["G2", "G1"])
        with self.assertRaises(ValueError):
            scenarios("gemm", "G1,all")
        attention = scenarios("attn", "A4,A3_fp8,A3_long")
        self.assertEqual([case["S_kv"] for case in attention], [16384, 512, 4096])
        self.assertEqual(scenarios("attn", "A4")[0]["S_kv"], 16384)

    def test_short_sample_slot_count(self):
        self.assertGreaterEqual(slot_count(9.5) * 9.5, TARGET_US)
        self.assertEqual(slot_count(0.1), MAX_SLOTS)
        with self.assertRaises(ValueError):
            slot_count(0)

    @patch("modal_runner.timing.warm_graph_replays", return_value=201.0)
    def test_warm_graph_pairs_share_graph_length_and_prime_each_subject(self, warmup):
        rows = [{"timing_modes": {}}, {"timing_modes": {}}]
        ready = [(row, Mock(), None) for row in rows]
        graphs = [Mock(), Mock()]
        with patch("modal_runner.timing.capture_sequence", side_effect=graphs) as capture:
            with patch("modal_runner.timing.event_samples", return_value=[[100.0], [120.0]]) as sample:
                measure_warm_graphs(None, ready, [[4.0], [9.0]], {"seed": 41, "samples": 1})
        warmup.assert_called_once_with(None, [graph.replay for graph in graphs])
        self.assertEqual(sample.call_args.kwargs["prime"], [graph.replay for graph in graphs])
        count = len(capture.call_args_list[0].args[1])
        self.assertEqual(len(capture.call_args_list[1].args[1]), count)
        for row, elapsed in zip(rows, (100, 120)):
            mode = row["timing_modes"]["warm_graph_paired"]
            self.assertEqual(mode["protocol"], "paired_steady_v3")
            self.assertGreaterEqual(mode["warmup_ms"], 200)
            self.assertEqual(mode["samples_us"], [elapsed / count])

    def test_distribution_statistics(self):
        stats = latency_statistics([10.0, 12.0, 14.0])
        self.assertEqual(stats["median_us"], 12.0)
        self.assertAlmostEqual(stats["p10_us"], 10.4)
        self.assertAlmostEqual(stats["p90_us"], 13.6)
        self.assertEqual(stats["iqr_us"], 2)
        self.assertGreater(stats["cv_pct"], 0)
        self.assertEqual(latency_statistics([10.0])["cv_pct"], 0)

    @patch("modal_runner.timing.subprocess.check_output")
    def test_gpu_counters_may_be_unavailable(self, output):
        output.return_value = "1650, 3996, [N/A], 42\n"
        self.assertEqual(hardware_sample(), dict(sm_clock_mhz=1650, mem_clock_mhz=3996, power_w=None, temp_c=42))
        output.side_effect = FileNotFoundError()
        self.assertTrue(all(value is None for value in hardware_sample().values()))

    def test_cli_keeps_legacy_and_graph_options(self):
        cli = parser()
        self.assertEqual(cli.parse_args(["bench", "--op", "gemm", "--timing", "single"]).timing, "single")
        self.assertEqual(cli.parse_args(["bench", "--op", "attn", "--timing", "graph"]).timing, "graph")

    def test_fp8_selectors(self):
        selectors = ["A4", "A4_long", "A3_fp8", "A3_long", "A3_layer_fp8"]
        self.assertEqual(scenarios("attn", "all"), scenarios("attn", ",".join(selectors)))
        for key in ["A3", "A3_v2", "A3_sweep"]:
            with self.assertRaises(ValueError):
                scenarios("attn", key)
