import unittest

from lab import scenarios
from local_analysis.calc_metrics import summarize


class GroupedComparisonTest(unittest.TestCase):
    def test_native_comparisons_require_matching_paired_samples(self):
        case = scenarios("gemm", "G7")[0]

        def row(name, kind, backend, us):
            paired = dict(protocol="paired_steady_v3", launches_per_sample=16,
                          samples_us=[us, us * 2, us * 3])
            return dict(name=name, kind=kind, backend=backend, dtype=case["dtype"],
                        samples_us=[5, 5, 5], timing_modes=dict(warm_graph_paired=paired))

        custom = row("grouped", "研发", "custom", 10)
        cutlass = row("CUTLASS", "开源", "cutlass_kGrouped", 15)
        flash = row("FlashInfer", "闭源库", "flashinfer_cudnn", 12)
        loop = row("expert loop", "开源", "loop", 30)
        flash["timing_modes"].clear()
        group = dict(scenario=case, implementations=[custom, cutlass, flash, loop])
        summarize([group])
        pairs = custom["paired_vs_grouped"]
        self.assertEqual(set(pairs), {"CUTLASS", "FlashInfer"})
        self.assertEqual(pairs["CUTLASS"]["ci95"], [1.5, 1.5])
        self.assertIsNone(pairs["FlashInfer"])
