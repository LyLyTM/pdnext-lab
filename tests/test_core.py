import unittest

from pdnext_lab.core import (
    Cluster, Roofline, afd_beats_colocated, expected_distinct_experts,
    expert_route_probs, goodput, inversion_index, inversion_threshold,
    kv_capacity_gb, lognormal_requests, max_concurrency, pack_requests,
    preemptive_yield_tradeoff, prefill_chunk_tradeoff, saved_weights_gb,
    simulate_distinct_experts, simulate_pool_utilization, stranded_gb,
)

STRATEGIES = ["colocated", "pd_disagg", "afd_local", "unified_pool"]


class TestCapacity(unittest.TestCase):
    def test_unified_pool_dominates_afd_local(self):
        for hbm in (80, 141, 192, 288):
            for wf in (150, 300, 600):
                c = Cluster(hbm_gb=hbm, w_ffn_gb=wf)
                self.assertGreaterEqual(kv_capacity_gb(c, "unified_pool"),
                                        kv_capacity_gb(c, "afd_local"))

    def test_unified_minus_afd_is_stranded(self):
        c = Cluster()
        self.assertAlmostEqual(
            kv_capacity_gb(c, "unified_pool") - kv_capacity_gb(c, "afd_local"),
            stranded_gb(c))

    def test_afd_minus_colocated_identity(self):
        # AFD - colocated = saved FFN shards - stranded FFN HBM.
        for hbm in (80, 192, 288):
            for wf in (150, 300):
                if wf / 4 > hbm - 8:  # FFN shard must fit for identity
                    continue
                c = Cluster(hbm_gb=hbm, w_ffn_gb=wf)
                diff = kv_capacity_gb(c, "afd_local") - kv_capacity_gb(c, "colocated")
                self.assertAlmostEqual(diff, saved_weights_gb(c) - stranded_gb(c))

    def test_capacity_inversion_at_high_hbm(self):
        # Small weights + big HBM: stranded memory swamps the saving.
        self.assertFalse(afd_beats_colocated(Cluster(hbm_gb=288, w_ffn_gb=150)))
        # Tight HBM + big weights: AFD wins on KV.
        self.assertTrue(afd_beats_colocated(Cluster(hbm_gb=80, w_ffn_gb=300)))

    def test_lower_precision_worsens_inversion(self):
        # Halving FFN bytes (NVFP4-style) strands more HBM under local KV.
        fp8 = Cluster(hbm_gb=192, w_ffn_gb=300)
        fp4 = Cluster(hbm_gb=192, w_ffn_gb=150)
        self.assertGreater(stranded_gb(fp4), stranded_gb(fp8))
        self.assertGreater(inversion_index(fp4), inversion_index(fp8))

    def test_pd_disagg_pays_duplication(self):
        c = Cluster()
        self.assertLess(kv_capacity_gb(c, "pd_disagg"),
                        kv_capacity_gb(c, "colocated"))

    def test_infeasible_when_weights_exceed_hbm(self):
        c = Cluster(hbm_gb=80, w_ffn_gb=600)
        self.assertLessEqual(kv_capacity_gb(c, "pd_disagg"), 0)
        self.assertEqual(max_concurrency(c, "pd_disagg", 8192), 0)

    def test_concurrency_scales_inverse_context(self):
        c = Cluster()
        c8 = max_concurrency(c, "unified_pool", 8192)
        c32 = max_concurrency(c, "unified_pool", 32768)
        self.assertGreater(c8, 3.5 * c32)
        self.assertLess(c8, 4.5 * c32)

    def test_slot_limit_caps_concurrency(self):
        c = Cluster()
        self.assertEqual(max_concurrency(c, "unified_pool", 8192, slot_limit=16), 16)

    def test_unknown_strategy_rejected(self):
        with self.assertRaises(ValueError):
            kv_capacity_gb(Cluster(), "magic")

    def test_inversion_law_sides(self):
        c = Cluster()
        self.assertGreater(inversion_index(c), inversion_threshold(c))


class TestRoofline(unittest.TestCase):
    def test_route_probs_sum_to_top_k(self):
        for skew in (0.0, 0.5, 1.0):
            self.assertAlmostEqual(sum(expert_route_probs(256, 8, skew)), 8.0)

    def test_distinct_experts_bounds(self):
        p = expert_route_probs(256, 8, 0.0)
        self.assertAlmostEqual(expected_distinct_experts(1, p), 8.0)
        self.assertLessEqual(expected_distinct_experts(100000, p), 256.0)
        self.assertGreater(expected_distinct_experts(100000, p), 255.0)

    def test_skew_reduces_distinct_experts(self):
        uniform = expected_distinct_experts(32, expert_route_probs(256, 8, 0.0))
        skewed = expected_distinct_experts(32, expert_route_probs(256, 8, 1.0))
        self.assertLess(skewed, uniform)

    def test_distinct_formula_matches_monte_carlo(self):
        exact = expected_distinct_experts(32, expert_route_probs(256, 8, 0.5))
        mc = simulate_distinct_experts(32, 256, 8, 0.5, trials=300, seed=1)
        self.assertAlmostEqual(exact, mc, delta=4.0)

    def test_independent_approx_underestimates_under_skew(self):
        # Top-k without replacement forces diversity the independent
        # per-expert formula misses, more so as routing skews.
        exact = expected_distinct_experts(32, expert_route_probs(256, 8, 1.0))
        mc = simulate_distinct_experts(32, 256, 8, 1.0, trials=200, seed=1)
        self.assertGreater(mc, exact + 3.0)

    def test_decode_is_memory_bound_at_serving_batches(self):
        r = Roofline()
        for batch in (8, 32, 128, 512):
            _, mem, comp = r.step_ms(batch)
            self.assertGreater(mem, 5 * comp)

    def test_precision_cuts_memory_not_compute(self):
        fp8 = Roofline(expert_gb=1.17)
        fp4 = Roofline(expert_gb=0.58)
        _, mem8, comp8 = fp8.step_ms(128)
        _, mem4, comp4 = fp4.step_ms(128)
        self.assertLess(mem4, 0.6 * mem8)
        self.assertAlmostEqual(comp8, comp4)

    def test_step_time_saturates_with_batch(self):
        r = Roofline()
        t128, _, _ = r.step_ms(128)
        t512, _, _ = r.step_ms(512)
        # 4x batch costs far less than 4x step time once experts saturate.
        self.assertLess(t512, 1.3 * t128)


class TestGoodput(unittest.TestCase):
    def test_long_context_binds_on_kv_for_pd(self):
        c, r = Cluster(), Roofline()
        g = goodput(c, r, "pd_disagg", 131072)
        self.assertEqual(g["binding"], "kv")
        self.assertEqual(g["concurrency"], g["kv_slots"])

    def test_short_context_binds_on_tpot(self):
        c, r = Cluster(), Roofline()
        g = goodput(c, r, "unified_pool", 8192)
        self.assertEqual(g["binding"], "tpot")
        self.assertLessEqual(g["tpot_ms"], 20.0)

    def test_unified_pool_wins_long_context(self):
        c, r = Cluster(), Roofline()
        results = {s: goodput(c, r, s, 131072)["tokens_per_s"] for s in STRATEGIES}
        self.assertEqual(max(results, key=results.get), "unified_pool")

    def test_colocated_stall_costs_goodput(self):
        c, r = Cluster(), Roofline()
        self.assertLess(goodput(c, r, "colocated", 32768)["tokens_per_s"],
                        goodput(c, r, "pd_disagg", 32768)["tokens_per_s"])

    def test_infeasible_strategy_zero_goodput(self):
        c = Cluster(hbm_gb=80, w_ffn_gb=600)
        g = goodput(c, Roofline(), "pd_disagg", 8192)
        self.assertEqual(g["tokens_per_s"], 0.0)
        self.assertEqual(g["binding"], "infeasible")


class TestPoolsAndPrefill(unittest.TestCase):
    def test_pack_requests_respects_pool_boundaries(self):
        # A 60 GB request never fits a 50 GB local pool, fits unified.
        self.assertEqual(pack_requests([50, 50], [60]), 0)
        self.assertEqual(pack_requests([100], [60]), 1)

    def test_unified_pool_higher_utilization(self):
        local = simulate_pool_utilization([50] * 4, 20, 0.8, seed=3)
        unified = simulate_pool_utilization([200], 20, 0.8, seed=3)
        self.assertGreater(unified["utilization"], local["utilization"] + 0.03)

    def test_lognormal_requests_positive(self):
        self.assertTrue(all(x > 0 for x in lognormal_requests(50, 10, 0.8)))

    def test_smaller_chunks_cut_stall_stretch_ttft(self):
        big = prefill_chunk_tradeoff(32768, 4096)
        small = prefill_chunk_tradeoff(32768, 256)
        self.assertLess(small["max_decode_stall_ms"], big["max_decode_stall_ms"])
        self.assertGreater(small["ttft_ms"], big["ttft_ms"])

    def test_preemptive_yield_beats_chunking_on_ttft(self):
        chunk = prefill_chunk_tradeoff(32768, 256)
        yld = preemptive_yield_tradeoff(32768, 256)
        self.assertLess(yld["ttft_ms"], 0.7 * chunk["ttft_ms"])
        self.assertAlmostEqual(yld["max_decode_stall_ms"],
                               chunk["max_decode_stall_ms"], delta=0.1)


if __name__ == "__main__":
    unittest.main()
