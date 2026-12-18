"""Toy model of HBM capacity inversion in sparse-attention MoE serving.

Inspired by PD Next (arXiv:2612.26609). Pure-Python, no real model:
weights, KV cache and workspace compete for a fixed HBM budget per GPU,
and four placement strategies are compared on effective KV capacity,
routed-expert roofline step time, and goodput under a TPOT SLA.

Strategies (N GPUs total):
- colocated: every GPU holds attention + FFN weights, KV beside them;
  decode stalls while a prefill chunk runs on the same GPU.
- pd_disagg: half the GPUs prefill, half decode; weights duplicated on
  both sides, KV only lives on decode GPUs.
- afd_local: attention GPUs hold attention weights + KV, FFN GPUs hold
  FFN weights only; the free HBM on FFN GPUs is stranded.
- unified_pool: like afd_local, but KV may also live in the free HBM of
  FFN GPUs (global unified pool), at a sparse-access bandwidth penalty.

All sizes are in GB unless noted. This is a mechanism toy, not a
reproduction of the paper's system numbers.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Cluster:
    n_gpu: int = 8
    hbm_gb: float = 192.0        # per GPU
    w_attn_gb: float = 30.0      # attention weights (replicated)
    w_ffn_gb: float = 300.0      # total FFN/expert weights, sharded over FFN GPUs
    reserved_gb: float = 8.0     # workspace / activations / fragmentation reserve
    kv_gb_per_1k_tokens: float = 0.35  # per sequence, all layers

    def __post_init__(self):
        if self.n_gpu < 2 or self.n_gpu % 2:
            raise ValueError("n_gpu must be even and >= 2")
        if min(self.hbm_gb, self.w_attn_gb, self.w_ffn_gb) <= 0:
            raise ValueError("sizes must be positive")


def split(cluster: Cluster) -> tuple[int, int]:
    """(n_attn_or_prefill, n_ffn_or_decode) for disaggregated strategies."""
    return cluster.n_gpu // 2, cluster.n_gpu // 2


def kv_capacity_gb(cluster: Cluster, strategy: str) -> float:
    """Total usable KV capacity across the node, GB (may be <= 0)."""
    m, wa, res = cluster.hbm_gb, cluster.w_attn_gb, cluster.reserved_gb
    n_a, n_f = split(cluster)
    wf_shard = cluster.w_ffn_gb / n_f  # expert shard per FFN GPU
    if strategy == "colocated":
        # FFN sharded over all GPUs, attention replicated everywhere.
        return cluster.n_gpu * (m - wa - cluster.w_ffn_gb / cluster.n_gpu - res)
    if strategy == "pd_disagg":
        # Decode half holds full replicated attention + its FFN shard.
        return n_f * (m - wa - wf_shard - res)
    if strategy == "afd_local":
        return n_a * (m - wa - res)
    if strategy == "unified_pool":
        return n_a * (m - wa - res) + n_f * max(0.0, m - wf_shard - res)
    raise ValueError(strategy)


def stranded_gb(cluster: Cluster) -> float:
    """Free HBM on FFN GPUs that local-KV AFD cannot use for KV."""
    _, n_f = split(cluster)
    return n_f * max(0.0, cluster.hbm_gb - cluster.w_ffn_gb / n_f - cluster.reserved_gb)


def saved_weights_gb(cluster: Cluster) -> float:
    """Weight bytes AFD avoids duplicating vs colocated: FFN GPUs need
    not replicate the attention weights. Identity (tested):
    afd_local KV - colocated KV = saved_weights - stranded."""
    _, n_f = split(cluster)
    return n_f * cluster.w_attn_gb


def inversion_index(cluster: Cluster) -> float:
    """Left side of the paper's dimensionless law, N_F * M_gpu / W_F,
    with W_F read as the per-FFN-GPU expert shard."""
    _, n_f = split(cluster)
    return n_f * cluster.hbm_gb / (cluster.w_ffn_gb / n_f)


def inversion_threshold(cluster: Cluster) -> float:
    """Right side of the law: 2 + M_res,F / W_F (per-shard reading)."""
    _, n_f = split(cluster)
    return 2.0 + cluster.reserved_gb / (cluster.w_ffn_gb / n_f)


def afd_beats_colocated(cluster: Cluster) -> bool:
    return kv_capacity_gb(cluster, "afd_local") > kv_capacity_gb(cluster, "colocated")


def max_concurrency(cluster: Cluster, strategy: str, context_tokens: int,
                    slot_limit: int | None = None) -> int:
    cap = kv_capacity_gb(cluster, strategy)
    if cap <= 0:
        return 0
    per_seq = cluster.kv_gb_per_1k_tokens * context_tokens / 1000.0
    c = int(cap // per_seq)
    if slot_limit is not None:
        c = min(c, slot_limit)
    return max(0, c)


# --- Routed-expert roofline (Gamma-Poisson flavour) -----------------------

def expert_route_probs(n_experts: int, top_k: int, skew: float) -> list[float]:
    """Per-token probability of routing to each expert.

    Popularity follows a Zipf-like profile with exponent `skew`
    (0 = uniform). Probabilities sum to top_k (each token picks top_k).
    """
    if not 1 <= top_k <= n_experts:
        raise ValueError("top_k out of range")
    weights = [(i + 1) ** (-skew) for i in range(n_experts)]
    total = sum(weights)
    return [top_k * w / total for w in weights]


def expected_distinct_experts(batch: int, probs: list[float]) -> float:
    """E[#experts touched by `batch` tokens] = sum_i 1-(1-p_i)^batch."""
    return sum(1.0 - (1.0 - min(p, 1.0)) ** batch for p in probs)


def simulate_distinct_experts(batch: int, n_experts: int, top_k: int,
                              skew: float, trials: int, seed: int = 0) -> float:
    rng = random.Random(seed)
    weights = [(i + 1) ** (-skew) for i in range(n_experts)]
    total = sum(weights)
    cum, acc = [], 0.0
    for w in weights:
        acc += w / total
        cum.append(acc)
    seen_total = 0
    for _ in range(trials):
        seen = set()
        for _ in range(batch):
            picked = set()
            while len(picked) < top_k:
                x = rng.random()
                lo, hi = 0, n_experts - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if cum[mid] < x:
                        lo = mid + 1
                    else:
                        hi = mid
                picked.add(lo)
            seen |= picked
        seen_total += len(seen)
    return seen_total / trials


@dataclass(frozen=True)
class Roofline:
    n_experts: int = 256
    top_k: int = 8
    expert_gb: float = 1.17       # bytes of one expert, all layers aggregated
    expert_params_b: float = 1.17  # billions of params per expert (precision-independent)
    hbm_bw_gb_s: float = 8000.0   # per node aggregate effective
    flops_tflops: float = 4000.0  # node aggregate effective
    kv_read_gb_per_seq: float = 0.02  # sparse-attention KV read per decode step
    fixed_ms: float = 1.5         # launch / comms floor per step

    def step_ms(self, batch: int, skew: float = 0.0,
                kv_bw_factor: float = 1.0) -> tuple[float, float, float]:
        """(total, memory_ms, compute_ms) for one decode step."""
        probs = expert_route_probs(self.n_experts, self.top_k, skew)
        distinct = expected_distinct_experts(batch, probs)
        weight_bytes = distinct * self.expert_gb
        kv_bytes = batch * self.kv_read_gb_per_seq
        mem_ms = (weight_bytes + kv_bytes / kv_bw_factor) / self.hbm_bw_gb_s * 1000.0
        # 2 FLOPs per parameter-token over routed experts only.
        flops = 2.0 * batch * self.top_k * self.expert_params_b * 1e9
        comp_ms = flops / (self.flops_tflops * 1e12) * 1000.0
        return max(mem_ms, comp_ms) + self.fixed_ms, mem_ms, comp_ms


# --- Goodput under a TPOT SLA --------------------------------------------

# Fraction of decode time lost to prefill interference, by strategy.
PREFILL_STALL = {
    "colocated": 0.35,     # decode waits behind prefill chunks
    "pd_disagg": 0.0,
    "afd_local": 0.05,
    "unified_pool": 0.02,  # preemptive expert sharing at graph boundary
}
# KV read bandwidth factor (remote/sparse access penalty).
KV_BW_FACTOR = {
    "colocated": 1.0,
    "pd_disagg": 1.0,
    "afd_local": 1.0,
    "unified_pool": 0.7,
}


def goodput(cluster: Cluster, roof: Roofline, strategy: str,
            context_tokens: int, tpot_sla_ms: float = 20.0,
            skew: float = 0.0, slot_limit: int | None = None) -> dict:
    """Best tokens/s with concurrency capped by KV slots and TPOT SLA."""
    cap_c = max_concurrency(cluster, strategy, context_tokens, slot_limit)
    stall = PREFILL_STALL[strategy]
    best = {"strategy": strategy, "concurrency": 0, "tpot_ms": None,
            "tokens_per_s": 0.0, "kv_slots": cap_c, "binding": "kv"}
    for c in range(1, cap_c + 1):
        step, _, _ = roof.step_ms(c, skew=skew, kv_bw_factor=KV_BW_FACTOR[strategy])
        tpot = step / (1.0 - stall)
        if tpot > tpot_sla_ms:
            if best["concurrency"] == c - 1 and c > 1:
                best["binding"] = "tpot"
            break
        tps = c / (tpot / 1000.0)
        if tps > best["tokens_per_s"]:
            best.update(concurrency=c, tpot_ms=tpot, tokens_per_s=tps)
    if cap_c == 0:
        best["binding"] = "infeasible"
    return best


# --- Fragmentation: per-GPU pools vs one unified pool ---------------------

def pack_requests(pool_sizes_gb: list[float], request_gb: list[float]) -> int:
    """Greedy first-fit of whole requests into pools; returns #admitted.

    A request's KV must fit in one pool (local-KV). A single unified
    pool is just pool_sizes_gb with one entry of the same total.
    """
    free = list(pool_sizes_gb)
    admitted = 0
    for req in request_gb:
        for i, f in enumerate(free):
            if f >= req:
                free[i] = f - req
                admitted += 1
                break
    return admitted


def lognormal_requests(n: int, median_gb: float, sigma: float,
                       seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    return [median_gb * math.exp(sigma * rng.gauss(0.0, 1.0)) for _ in range(n)]


# --- Prefill chunking: TTFT vs decode jitter ------------------------------

def prefill_chunk_tradeoff(prompt_tokens: int, chunk_tokens: int,
                           prefill_tok_s: float = 20000.0,
                           decode_step_ms: float = 10.0) -> dict:
    """Colocated chunked prefill: smaller chunks cut decode stall per
    chunk but stretch TTFT by interleaving decode steps."""
    n_chunks = math.ceil(prompt_tokens / chunk_tokens)
    chunk_ms = chunk_tokens / prefill_tok_s * 1000.0
    ttft_ms = n_chunks * (chunk_ms + decode_step_ms)
    return {"chunks": n_chunks, "max_decode_stall_ms": chunk_ms,
            "ttft_ms": ttft_ms}


def preemptive_yield_tradeoff(prompt_tokens: int, yield_every_tokens: int,
                              prefill_tok_s: float = 20000.0,
                              yield_cost_ms: float = 0.05,
                              decode_step_ms: float = 10.0) -> dict:
    """Tile-yielding prefill: yield at a fine grain for a small fixed
    cost instead of waiting out a whole chunk."""
    n_yields = math.ceil(prompt_tokens / yield_every_tokens)
    grain_ms = yield_every_tokens / prefill_tok_s * 1000.0
    ttft_ms = prompt_tokens / prefill_tok_s * 1000.0 + n_yields * yield_cost_ms
    return {"yields": n_yields, "max_decode_stall_ms": grain_ms + yield_cost_ms,
            "ttft_ms": ttft_ms}


def simulate_pool_utilization(pool_sizes_gb: list[float], median_gb: float,
                              sigma: float, steps: int = 4000,
                              arrival_rate: float = 0.9, mean_life: float = 40.0,
                              seed: int = 0) -> dict:
    """Online admission with departures: requests arrive (Poisson-ish),
    stay a geometrically distributed lifetime, and are admitted only if
    their whole KV fits in one pool. Returns mean occupied fraction of
    total capacity and the admission rate. Same arrival stream for any
    pool layout given the same seed, so layouts are comparable."""
    rng = random.Random(seed)
    free = list(pool_sizes_gb)
    active: list[tuple[int, int, float]] = []  # (depart_step, pool, size)
    occupied_area = 0.0
    arrived = admitted = 0
    total = sum(pool_sizes_gb)
    for t in range(steps):
        still = []
        for depart, pool, size in active:
            if depart <= t:
                free[pool] += size
            else:
                still.append((depart, pool, size))
        active = still
        # arrivals this step: 0,1,2 with mean arrival_rate
        n_arr = (rng.random() < arrival_rate) + (rng.random() < arrival_rate - 0.5)
        for _ in range(n_arr):
            arrived += 1
            size = median_gb * math.exp(sigma * rng.gauss(0.0, 1.0))
            life = max(1, int(rng.expovariate(1.0 / mean_life)))
            # best-fit pool
            cand = [(f, i) for i, f in enumerate(free) if f >= size]
            if cand:
                _, i = min(cand)
                free[i] -= size
                active.append((t + life, i, size))
                admitted += 1
        occupied_area += total - sum(free)
    return {"utilization": occupied_area / (steps * total),
            "admission_rate": admitted / arrived if arrived else 0.0,
            "arrived": arrived, "admitted": admitted}
