# pdnext-lab

Mô phỏng capacity inversion của HBM trong serving MoE attention thưa
ngữ cảnh dài, cảm hứng từ *PD Next: Reconciling Prefill and Decode for
High-Goodput Sparse-Attention MoE Serving*
([arXiv:2612.26609](https://arxiv.org/abs/2612.26609), nộp 16/12/2026).
Bài báo: trọng số MoE tĩnh tranh HBM với KV cache bền, nên dung lượng
KV hiệu dụng — không phải FLOPs — là nút thắt; tách Prefill/Decode nhân
đôi trọng số expert và chia nhỏ KV pool, colocate thì Decode khựng lúc
Prefill, còn AFD (Attention–FFN Disaggregation) không pool thì mắc
capacity inversion trên phần cứng HBM lớn/precision thấp: bộ nhớ FFN bị
mắc kẹt (stranded) vượt phần trọng số tiết kiệm được. Luật không thứ
nguyên của bài báo: `N_F·M_gpu/W_F > 2 + M_res,F/W_F`, kèm roofline
Gamma–Poisson cho expert được route. PD Next đáp bằng KV pool thống
nhất toàn cục trên mọi GPU Attention+FFN và chia sẻ expert preemptive ở
biên CUDA Graph; trên GLM-5.3 744B thắng baseline 1P1D cache-aware mạnh
nhất 1,73×, trên DeepSeek-V4-Pro 1,6T (1P1D bất khả thi) thắng
DP8+EP8 5,77× ở TPOT ≤20 ms.

Đây là mô hình đồ chơi toán thuần (Python thuần, không model thật),
không tái lập số liệu hệ thống của bài báo: 8 GPU, HBM/GPU và trọng số
FFN quét theo lưới, attention replicate 30 GB, reserved 8 GB/GPU, KV
0,35 GB/1K token/sequence; bốn chiến lược colocated / pd_disagg (1P1D)
/ afd_local / unified_pool, roofline expert route top-8/256, goodput tối
ưu concurrency dưới SLA TPOT 20 ms.

## Phát hiện chính

- **Đẳng thức kế toán của inversion:** `KV(afd_local) − KV(colocated)
  = saved − stranded`, trong đó saved là attention replication tránh
  được trên GPU FFN (4×30 = 120 GB, không đổi theo kích thước FFN) còn
  stranded là HBM trống trên GPU FFN mà KV local không dùng được. Ở
  192 GB HBM / FFN 300 GB: stranded 436 GB >> saved 120 GB nên
  afd_local chỉ còn 616 GB KV so với colocated 932 GB — inversion hoàn
  toàn, dù AFD "tiết kiệm trọng số". AFD chỉ thắng colocated ở góc HBM
  chật + trọng số lớn (80 GB/FFN 300: 168 so 36 GB).
- **Precision thấp làm inversion tệ hơn, nghịch trực giác.** Hạ FFN
  600 → 300 → 150 GB (BF16 → FP8 → FP4) ở 192 GB HBM: KV afd_local
  đứng yên 616 GB trong khi stranded phình 136 → 436 → 586 GB và
  colocated hưởng trọn phần nhẹ đi (632 → 932 → 1.082 GB). Lượng tử hoá
  chỉ giúp chiến lược dùng được HBM giải phóng; pool thống nhất lấy
  lại đúng phần stranded (752 → 1.052 → 1.202 GB, luôn đứng đầu).
  Đây đúng chế độ "high-HBM, low-precision" bài báo cảnh báo.
- **1P1D chết trước vì nhân đôi trọng số.** KV pd_disagg luôn thấp
  nhất trong các chiến lược khả thi và âm (bất khả thi) khi shard FFN
  + attention vượt HBM: FFN ≥600 GB ở 192 GB HBM, hoặc FFN 300 GB ở
  80 GB HBM. Ở ctx 128K goodput pd_disagg rơi 854 → 749 → 611 → 0
  tok/s khi FFN 150 → 600 GB, trong khi unified_pool chỉ 1.022 → 952.
- **Nút thắt lật theo độ dài ngữ cảnh.** Ctx 8K–32K mọi chiến lược đều
  bind ở TPOT (concurrency 11–21 << slot KV), thứ hạng quyết bởi stall
  prefill: pd_disagg 1.062 > unified 1.022 > afd_local 975 >
  colocated 569 tok/s. Ctx 128K, pd_disagg/afd_local bind ở slot KV
  (6/13 sequence) còn unified_pool vẫn bind TPOT ở C=20: 1.022 tok/s,
  gấp 1,36× pd_disagg và 1,80× colocated trong mô hình này. Dung lượng
  KV chỉ mua goodput khi ngữ cảnh đủ dài để slot là nút thắt.
- **Decode là bài toán băng thông, không phải FLOPs — ở mọi batch
  serving thực tế.** Expert phân biệt bão hoà nhanh (batch 32: 163/256
  expert, batch 128: 252/256), nên thời gian bước gần phẳng: batch
  128 → 512 chỉ 38,6 → 40,2 ms. Compute chỉ 0,60 ms ở batch 128 so
  memory 37,1 ms; hạ precision expert cắt memory gần tuyến tính
  (BF16 73,9 → FP4 18,6 ms) mà compute không đổi. Skew routing giúp
  thật ở batch nhỏ (batch 32, skew 0 → 1: 163 → 97 expert phân biệt,
  bước 25,5 → 15,8 ms) nhưng biến mất khi bão hoà.
- **Công thức độc lập đánh giá thấp expert phân biệt khi routing
  lệch.** `Σ 1−(1−p_i)^B` khớp Monte Carlo top-k không hoàn lại ở
  skew 0–0,5 (147,3 so 149,1 tại batch 32) nhưng hụt rõ ở skew 1
  (96,9 so 106,1): chọn không hoàn lại ép đa dạng mà mô hình độc lập
  không thấy. Roofline kiểu Gamma–Poisson cần hiệu chỉnh này ở chế độ
  routing tập trung.
- **Pool thống nhất thắng ở mức chiếm dụng, thua ở tỉ lệ nhận.** Mô
  phỏng online có departure, request lognormal: utilization unified
  0,93–0,96 so local 0,84–0,92 (median 20 GB, σ=0,8: 0,947 so 0,881),
  nhưng admission rate local cao hơn (0,314 so 0,294) vì pool local từ
  chối request lớn và nhận nhiều request nhỏ. Đo bằng số request nhận
  sẽ kết luận ngược với đo bằng byte KV phục vụ.
- **Yield mịn gỡ đánh đổi chunking.** Prefill chunk 256 token giữ stall
  decode ≤12,8 ms nhưng TTFT 2.918 ms (128 lần chen bước decode);
  yield preemptive cùng độ mịn giữ nguyên stall mà TTFT chỉ 1.645 ms.
  Chunking trả giá TTFT tỉ lệ nghịch độ mịn, yield chỉ trả hằng số nhỏ
  mỗi lần nhường — đúng lý do bài báo yield ở biên graph thay vì chia
  chunk thô.

## Chạy

```bash
python3 -m unittest discover -s tests    # 29 test
python3 benchmarks/bench_pdnext.py       # 10 bảng, ~1 giây
```

## Cấu trúc

- `pdnext_lab/core.py` — dung lượng KV 4 chiến lược, stranded/saved +
  đẳng thức inversion, luật không thứ nguyên, concurrency theo ngữ
  cảnh, expert phân biệt (công thức + Monte Carlo), roofline bước
  decode, goodput dưới SLA TPOT, mô phỏng pool online có departure,
  đánh đổi chunk/yield prefill.
- `tests/test_core.py` — 29 test.
- `benchmarks/bench_pdnext.py` — 10 bảng số liệu ở trên.

## English summary

Toy simulation of HBM capacity inversion in long-context sparse-
attention MoE serving (PD Next, arXiv:2612.26609). Four placements
(colocated, 1P1D disaggregated, local-KV AFD, unified KV pool) are
compared on effective KV capacity, a routed-expert roofline, and
goodput under a 20 ms TPOT SLA. Findings: AFD-vs-colocated KV obeys
`saved − stranded` exactly, and stranded HBM swamps the saving at
high HBM / low precision (quantization only helps placements that can
use the freed memory); 1P1D goes infeasible first as weights grow;
the binding constraint flips from TPOT to KV slots with context
length; decode steps are memory-bound with saturating distinct-expert
counts, and the independent per-expert formula underestimates distinct
experts under skewed top-k routing; a unified pool wins on KV
utilization while losing on admission count; fine-grained preemptive
yield removes the chunking TTFT/stall tradeoff.
