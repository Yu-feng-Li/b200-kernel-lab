import unittest

from lab.gemm_policy import decode_regime, dense_nvfp4_policy
from lab import scenarios


class DecodePolicyTest(unittest.TestCase):
    def test_holdouts_are_disjoint_and_admitted(self):
        training = scenarios("gemm", "G1,G2,G6")
        self.assertEqual({decode_regime(c["M"], c["N"], c["K"]) for c in training},
                         {"streaming", "short_k", "underfilled"})
        held = scenarios("gemm", "D1,D8,D32,D64")
        for case in held:
            shape = [case[k] for k in ("M", "N", "K")]
            self.assertFalse(any(shape == [c[k] for k in ("M", "N", "K")] for c in training))
            policy = dense_nvfp4_policy(*shape)
            self.assertTrue(policy["one_tile"])
            self.assertGreaterEqual(policy["tile"][1], min(case["M"], 64))
        with self.assertRaises(ValueError):
            dense_nvfp4_policy(8, 1025, 128)

    def test_pdl_policy_covers_decode_and_keeps_large_dispatch_separate(self):
        for c in scenarios("gemm", "G1,G2,G6,D1,D8,D32,D64,H4,H48,H96"):
            policy = dense_nvfp4_policy(c["M"], c["N"], c["K"])
            self.assertTrue(policy["pdl"] and policy["one_tile"])
            self.assertEqual(policy["resident"], c["K"] <= 1024 or (c["M"] <= 16 and c["K"] <= 2304))
            self.assertTrue(policy["trim_k_tail"] and policy["late_wait"])
        large = dense_nvfp4_policy(4096, 4608, 5120)
        self.assertTrue(large["pdl"] and large["dynamic_schedule"])
        self.assertEqual(large["cluster"], (2, 1))
        self.assertNotIn("resident", large)

    def test_large_shapes_select_distinct_schedules_and_formats(self):
        from lab.gemm_policy import dense_mxfp4_policy

        short = dense_nvfp4_policy(2048, 32768, 1024)
        self.assertEqual(short["k_unroll"], 2)
        self.assertFalse(short.get("dynamic_schedule", False))
        medium = dense_nvfp4_policy(4096, 4608, 5120)
        self.assertEqual((medium["writeback_n"], medium["k_unroll"]), (64, 4))
        self.assertTrue(medium["pipelined_store"])
        long = dense_nvfp4_policy(8192, 8192, 16384)
        self.assertEqual(long["swizzle_size"], 16)
        self.assertTrue(long["pdl"] and long["pipelined_store"])
        self.assertEqual((long["k_unroll"], long["writeback_n"], long["store_cache"]), (4, 64, "first"))
        self.assertEqual(long["load_cache_policy"], ("last", None, None, None))
        for shape in ((4096, 8192, 16384), (8192, 4096, 16384), (8192, 8192, 8192)):
            other = dense_nvfp4_policy(*shape)
            self.assertFalse(other["pdl"] or other["pipelined_store"])
        peak = dense_mxfp4_policy(scenarios("gemm", "G5")[0])
        self.assertEqual(peak["swizzle_size"], 8)
        self.assertTrue(peak["dynamic_schedule"])
