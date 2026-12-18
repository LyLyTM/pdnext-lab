"""10 tables behind the README numbers. Run: python3 benchmarks/bench_pdnext.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pdnext_lab.core import (  # noqa: E402
    Cluster, Roofline, expected_distinct_experts, expert_route_probs,
    goodput, inversion_index, inversion_threshold, kv_capacity_gb,
    max_concurrency, preemptive_yield_tradeoff, prefill_chunk_tradeoff,
    saved_weights_gb, simulate_distinct_experts, simulate_pool_utilization,
    stranded_gb,
)

S = ["colocated", "pd_disagg", "afd_local", "unified_pool"]


def table(title):
    print(f"\n== {title} ==")


table("1. KV capacity (GB) by HBM x FFN weights; stranded vs saved")
print("HBM  W_FFN | " + " ".join(f"{s:>13}" for s in S) + " | stranded saved  law_idx/thr")
for hbm in (80, 141, 192, 288, 384):
    for wf in (150, 300, 600):
        c = Cluster(hbm_gb=hbm, w_ffn_gb=wf)
        caps = " ".join(f"{kv_capacity_gb(c, s):13.0f}" for s in S)
        print(f"{hbm:3} {wf:6} | {caps} | {stranded_gb(c):8.0f} {saved_weights_gb(c):5.0f}"
              f"  {inversion_index(c):6.2f}/{inversion_threshold(c):.2f}")

table("2. Precision: halving FFN bytes (192 GB HBM) strands more under local KV")
for label, wf in (("BF16-ish 600", 600), ("FP8-ish 300", 300), ("FP4-ish 150", 150)):
    c = Cluster(hbm_gb=192, w_ffn_gb=wf)
    print(f"{label:14} afd_local={kv_capacity_gb(c, 'afd_local'):.0f} "
          f"unified={kv_capacity_gb(c, 'unified_pool'):.0f} "
          f"stranded={stranded_gb(c):.0f} colocated={kv_capacity_gb(c, 'colocated'):.0f}")

table("3. Max concurrency by context (192 GB, W_FFN=300)")
c = Cluster()
for ctx in (8192, 32768, 131072, 262144):
    print(f"ctx={ctx:6} " + " ".join(f"{s}={max_concurrency(c, s, ctx)}" for s in S))

table("4. Distinct routed experts: formula vs Monte Carlo (E=256, top-8)")
for batch in (8, 32, 128):
    for skew in (0.0, 0.5, 1.0):
        exact = expected_distinct_experts(batch, expert_route_probs(256, 8, skew))
        mc = simulate_distinct_experts(batch, 256, 8, skew, trials=200, seed=1)
        print(f"batch={batch:4} skew={skew} exact={exact:6.1f} mc={mc:6.1f}")

table("5. Decode step roofline ms (total / memory / compute) by batch x skew")
r = Roofline()
for batch in (1, 8, 32, 128, 512, 2048):
    row = "  ".join(
        f"skew{skew}: {r.step_ms(batch, skew)[0]:6.2f}/{r.step_ms(batch, skew)[1]:6.2f}"
        f"/{r.step_ms(batch, skew)[2]:5.2f}" for skew in (0.0, 0.5, 1.0))
    print(f"batch={batch:5} {row}")

table("6. Expert precision cuts memory time, not compute (batch=128)")
for label, eg in (("BF16 2.34GB", 2.34), ("FP8 1.17GB", 1.17),
                  ("FP4 0.58GB", 0.58), ("FP2 0.29GB", 0.29)):
    total, mem, comp = Roofline(expert_gb=eg).step_ms(128)
    print(f"{label:12} total={total:6.2f} mem={mem:6.2f} comp={comp:5.2f}")

table("7. Goodput under TPOT<=20ms by context (192 GB, W_FFN=300)")
for ctx in (8192, 32768, 131072):
    for s in S:
        g = goodput(c, r, s, ctx)
        print(f"ctx={ctx:6} {s:13} C={g['concurrency']:3} kv_slots={g['kv_slots']:3} "
              f"tpot={g['tpot_ms'] or 0:5.1f} tok/s={g['tokens_per_s']:7.0f} bind={g['binding']}")

table("8. Goodput when weights grow (ctx=128K): 1P1D infeasibility frontier")
for wf in (150, 300, 450, 600, 750):
    cc = Cluster(w_ffn_gb=wf)
    print(f"W_FFN={wf:4} " + "  ".join(
        f"{s}={goodput(cc, r, s, 131072)['tokens_per_s']:.0f}" for s in S))

table("9. Fragmentation: 4 local pools x50GB vs unified 200GB (online, departures)")
for sigma in (0.0, 0.4, 0.8, 1.2):
    for med in (10, 20, 35):
        local = simulate_pool_utilization([50] * 4, med, sigma, seed=3)
        unified = simulate_pool_utilization([200], med, sigma, seed=3)
        print(f"sigma={sigma} median={med:2}GB util local={local['utilization']:.3f} "
              f"unified={unified['utilization']:.3f} "
              f"admit local={local['admission_rate']:.3f} unified={unified['admission_rate']:.3f}")

table("10. Prefill chunking vs preemptive yield (32K prompt, colocated)")
for grain in (256, 1024, 4096, 16384):
    ch = prefill_chunk_tradeoff(32768, grain)
    yl = preemptive_yield_tradeoff(32768, grain)
    print(f"grain={grain:6} chunk stall={ch['max_decode_stall_ms']:7.1f}ms ttft={ch['ttft_ms']:7.0f}ms"
          f" | yield stall={yl['max_decode_stall_ms']:7.1f}ms ttft={yl['ttft_ms']:7.0f}ms")
