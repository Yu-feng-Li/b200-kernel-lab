import unittest

from scripts.build_readme_tables import END, START, Evidence, matched_pair, replace_table


class ReadmeTablesTest(unittest.TestCase):
    def test_compare_only_the_requested_format_and_timing_mode(self):
        def row(name, kind, dtype, cold=None, graph=None):
            modes = {"warm_graph": {"median_us": graph}} if graph else {}
            if cold:
                modes["cold_single"] = {"median_us": cold}
            return dict(name=name, kind=kind, dtype=dtype, median_us=graph or cold, timing_modes=modes)

        group = {"implementations": [
            row("graph-only", "研发", "nvfp4", graph=1),
            row("custom", "研发", "nvfp4", cold=5, graph=2),
            row("target-library", "对照实现", "nvfp4", cold=8, graph=3),
            row("other-format", "开源", "mxfp4", cold=2),
            row("slower", "闭源库", "nvfp4", cold=11),
        ]}
        evidence = Evidence("test", "case", "run", dtype="nvfp4", wrapped_baseline="target-library")
        (custom_us, custom), (library_us, library) = matched_pair(group, evidence)
        self.assertEqual((custom_us, custom["name"]), (5, "custom"))
        self.assertEqual((library_us, library["name"]), (8, "target-library"))

    def test_fp8_mla_keeps_higher_precision_reference_out_of_main_ratio(self):
        rows = [dict(name=name, kind=kind, dtype=dtype, timing_modes={"cold_single": {"median_us": us}})
                for name, kind, dtype, us in (("native", "研发", "e4m3q_e4m3p_e4m3kv", 4),
                                              ("FA4", "开源", "bf16", 2), ("FlashInfer", "开源", "fp8", 5))]
        evidence = Evidence("A3", "case", "frozen", wrapped_baseline="FlashInfer", custom="native")
        self.assertEqual(matched_pair({"implementations": rows}, evidence)[1][1]["name"], "FlashInfer")

    def test_generated_block_replacement_preserves_surrounding_prose(self):
        draft = f"before\n{START}\nold\n{END}\nafter\n"
        self.assertEqual(replace_table(draft, "new"), f"before\n{START}\nnew\n{END}\nafter\n")
        with self.assertRaisesRegex(ValueError, "marker pair"):
            replace_table(f"{END}\n{START}", "new")

    def test_frozen_entry_is_pinned_even_if_a_comparison_is_faster(self):
        def row(name, kind, us):
            return dict(name=name, kind=kind, dtype="nvfp4",
                        timing_modes={"warm_graph": {"median_us": us}})
        group = {"implementations": [row("old candidate", "对照实现", 3), row("gemm_v7", "研发", 4),
                                     row("cuBLASLt NVFP4", "闭源库", 5)]}
        evidence = Evidence("G3", "case", "frozen", "warm_graph", "nvfp4", custom="gemm_v7")
        self.assertEqual(matched_pair(group, evidence)[0][1]["name"], "gemm_v7")
