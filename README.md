# How to Run Qwen4-35B on an RTX 3060 Ti (8 GB VRAM) at 142+ tok/s Decode and 2,190+ tok/s Prefill

> **Full self-contained HTML article:** [`docs/index.html`](docs/index.html) (offline-ready, light/dark mode, print-to-PDF ready)

A reproducible systems-engineering deep dive into running **Qwen4-35B-A3B** (35B total parameters, ~3B active per token) locally on an **8 GB NVIDIA GeForce RTX 3060 Ti** (`sm_86`) at **256K–512K context**—covering **Basalt-Ampere** (`EXL3 3.65bpw Q8`, DFlash 2 speculative decoding, paged `fp16` KV), **PolyStrata `v0.2.20-poly.14`** (`GSQ-RCO IQ3_XXS`, `UD-IQ4_XS`, BasinKV vs. dense `Q8_0`), a **77-question deterministic quality benchmark suite**, and the **GPU/CPU thermal throttling discovery** that made lowering power *faster* than stock.

| Headline Metric | Result | Context / Notes |
|---|---:|---|
| **Production Decode (`Basalt EXL3 3.65 Q8`)** | **142.3 tok/s agg · 164.8 tok/s `qa3`** | 256K paged `fp16` (`kv-resident=20480`) at 130 W · **79 °C max** · **`144.6 / 169.3 tok/s`** at 64K |
| **63.4K Cold Prefill (`Basalt EXL3 3.65 Q8`)** | **2,191–2,198 tok/s (`28.8 s`)** | `2,296–2,315 tok/s` at 8.7K · up to **`2,912 tok/s`** (`21.8 s`) with `Basalt UD-Q3_K_XL` |
| **77-Question Quality Suite** | **75/77 (97.4%) @ 64K · 74/77 (96.1%) @ 256K** | **`15/15` unit-tested Python code**, `18/18` math (`EXL3 3.65 Q8` & `PolyStrata GSQ-RCO`) |
| **PolyStrata Best (`poly.14 GSQ-RCO IQ3_XXS`)** | **135.7 tok/s agg · 145.3 tok/s `qa3`** | 256K BasinKV (`r8k`), **75/77 (97.4%)**, `1,932–2,010 tok/s` (8.7K) / `1,109–1,122 tok/s` (63.4K) |
| **Max Verified Needle Context** | **310,473 tokens** | 512K BasinKV (`PolyStrata UD-IQ2_XS`), **101.0 tok/s** decode at 310K |
| **Thermal Throttling (Tuned)** | **0 events** | GPU `76–79 °C` (`130 W`) · CPU `87–89 °C` (`125 W`) under `255 W` combined load |

---

## 1. Test System

PCIe-streamed and hybrid CPU/GPU MoE inference depends on the entire memory hierarchy—VRAM hit rate, PCIe host-to-device bandwidth, pinned host RAM capacity, AVX-2/SIMD CPU execution, and NVMe load speed:

| Component | Specification |
|---|---|
| **CPU** | Intel Core i7-13700K (16 cores: 8 P-cores + 8 E-cores, 24 threads; stock boost 5.4 GHz, stock PL1/PL2 = 253 W; tuned **PL1 125 W / PL2 135 W / 5.0 GHz**) |
| **Compute GPU** | NVIDIA GeForce RTX 3060 Ti 8 GB GDDR6 (`sm_86`, PCIe Gen4 x16 — measured **23.4–23.6 GB/s** pinned H2D DMA, 83 °C thermal target; tuned **130 W**) |
| **Desktop Offload (iGPU)** | Intel UHD Graphics 770 driving the Linux desktop compositor, leaving the RTX 3060 Ti at **78–82 MiB / 8,192 MiB** idle |
| **System RAM** | 64 GB (`61 GiB` usable) — holds pinned host experts (`7.4–16.5 GiB`), KV buffers (`2.86–5.72 GiB` BasinKV or paged `fp16` backing), and n-gram OS page cache |
| **Storage** | 2× Samsung 980 PRO 1 TB NVMe SSDs (PCIe 4.0) — model startup in `1.7–7.7 s` (`4.4 s` for 256K `EXL3 3.65 Q8`) |
| **OS & Engines** | Ubuntu 26.04.1 LTS · Kernel `7.0.0-48-generic` · NVIDIA driver `595.112.07` (CUDA 13) · **Basalt-Ampere `v0.7.2-ampere.1`** (`sm_86`) & **PolyStrata `v0.2.20-poly.14` / `poly.11`** |

> **Why iGPU desktop offload is critical on 8 GB GPUs:** Every 500 MiB occupied by desktop compositors or browser surfaces directly evicts ~300–500 cached MoE experts from VRAM. Keeping the RTX 3060 Ti compute-only (`78–82 MiB` idle) unlocked both PolyStrata `UD-IQ4_XS` (256K BasinKV `r8k`) and **Basalt-Ampere `EXL3 3.65bpw Q8` (256K paged `fp16` KV)**.

![Test workstation hardware and thermal topology for Qwen4-35B local inference](docs/images/system-setup.svg)

---

## 2. Engine Architecture: From PolyStrata to Basalt-Ampere on 8 GB VRAM

Before settling on our current stack, we progressed through **[llama.cpp](https://github.com/ggml-org/llama.cpp)**, upstream **[Strata](https://github.com/Niko1221/Strata)**, **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** (by `simplexai-labs`, built on Strata by `Niko1221`), and finally **[Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere)** (the NVIDIA Ampere `sm_86` port of upstream **[Basalt](https://github.com/jesdga95/basalt)**). Full credit goes to all four projects' maintainers for making 35B MoE inference practical on 8 GB consumer cards.

**Qwen4-35B-A3B** (`qwen4exp`) combines two architectural properties that make 8 GB execution viable:

1. **Sparse MoE with power-law expert locality:** 10,496 routed experts across 40 MoE layers (~3B active parameters/token). Keeping the hottest experts in VRAM and the remainder in page-locked host RAM captures ~78–80% adaptive VRAM hit rates (`95.5%` on `GSQ-RCO`).
2. **Hybrid Gated DeltaNet (GDN) + Attention:** Only a small subset of layers (10–11 full-attention blocks) require a growing KV cache; all remaining layers use fixed-state Gated DeltaNet recurrence.

### How the Two Production Engines Differ

- **PolyStrata (`strata-poly`):** Uses a precomputed `--expert-profile`, host-side routing, and overlapped PCIe DMA expert transfers (`--stage-ring 1 --stage-next 1`), combined with tiered **BasinKV** (`int8` cold history in pinned RAM + FP16 GPU hot slab) and **MTP** drafting (`~82.5%` acceptance on `GSQ-RCO IQ3_XXS`).
- **Basalt-Ampere (`v0.7.2-ampere.1`):** Replaces static PCIe expert streaming during decode with:
  - **Adaptive GPU expert cache + AVX-2 CPU tier:** Missed experts execute on the 15-thread AVX-2 CPU tier while adaptive swaps keep hot experts in VRAM (`hit=77.8–80.1%`, **`pcie=0.0%` during decode**).
  - **Device-planned MoE tail (`DM_PAIRS`):** For formats covered by the fused CUDA kernels (such as `EXL3 3.65bpw`, `EXL3 4.17bpw`, and `UD-IQ4_XS`), all **40/40 layers** execute `decode device-planned tail + grouped kernels, prefill dequant GEMM`. By contrast, `GSQ-RCO IQ3_XXS` (all layers) and `UD-Q3_K_XL` (layers `0–23` `IQ3_S/Q4_K`) log `warning: the device-planned MoE tail is off`, limiting decode speed (`108–123 tok/s`).
  - **DFlash 2 block speculative decoding (`--spec 8`):** Streams `242.5 MiB` of pinned draft codebooks and delivers **77.3–79.1% draft acceptance (`dl=4.13–4.28` tokens/window)** on `EXL3 3.65 Q8` (`85.4%` / `dl=5.06` on hard math), driving aggregate decode to **`142.3–144.6 tok/s`** (`164.8–169.3 tok/s` on `qa3`).
  - **Direct NVMe N-Gram Streaming (`--ple-io direct`):** Streams the `23.4 GiB` `Q8_0` Per-Layer Embedding / n-gram table (`160,003,584` rows) row-by-row via the OS page cache with `0 MiB` VRAM and `0 MiB` pinned RAM overhead.

![Memory and PCIe streaming architecture for Qwen4-35B on RTX 3060 Ti](docs/images/memory-architecture.svg)

### Ampere (`sm_86`) Packaging Gotchas & Fixes

1. **`hc_fp8` crash on `sm_86`:** Upstream `Qwen4-35B-A3B-NVFP4.basalt` stores hyper-connections in `hc_fp8` only (`--one-copy`) and aborts on RTX 3060 Ti (`sm_86`) with `fp8_a8_gemm requires sm_89 or higher; SIGABRT`. Converting locally with `tools/convert/convert.py` emits **`hc8`** hyper-connections that run natively on `sm_86`.
2. **EXL3 N-gram row-width mismatch (`--ngram-from-base`):** Standalone EXL3 checkpoints store `128`-wide `ngram_embedding.safetensors` rows, whereas Basalt's EXL3R table expects `160`-wide rows. Passing **`--ngram-from-base`** (pointing at the base Qwen4 BF16 checkpoint) alongside **`--dense-q8-0`** builds the `39.18 GiB` `Qwen4-35B-A3B-EXL3-3.65-Q8.basalt` pack cleanly with `Q8_0` dense projections and full `Q8_0` n-gram precision.

### Why `--vram-reserve-mib 384` Is Still Required on a Dedicated GPU

Even with zero desktop surfaces on the RTX 3060 Ti, CUDA runtime allocations (`cudaGraphInstantiate`, cuBLAS/cublasLt workspaces, and long-prefill scratch buffers) occur outside the engine's expert pool. Both engines rely on a `384 MiB` reserve:

```text
strata-poly: VRAM pool: 3780 MiB claimed for the run (the card had 4164 MiB free; margin left outside it 384 MiB)
strata-poly: VRAM pressure guard: dxgi=0/0 MiB cuda_free=352 MiB -> arena=3748 MiB vpool=0 MiB released=32 MiB
```

And in Basalt-Ampere (`256K`, `vram-reserve-mib=384`, `kv-resident=20480`):

```text
[server] Qwen4-35B-A3B EXL3 3.65bpw Q8  reserve=384MiB kv-resident=20480 ctx=262144 kv=fp16 spec=8 vision=gpu0
[server] placed   ram 10.3GiB 3.2s
[server] placed   cuda0 5.8GiB 3.9s
[server] loaded   16.1GiB 4.4s  cuda0=5.8GiB ram=10.3GiB
[server] kv       0.5/0.9GiB cuda0 elastic slots=1 ceiling=262144
```

### Shared PLE Shard Note (PolyStrata GGUFs)

Both `UD-IQ4_XS` (`30 GB`: `20 GB` shard 1 + `11 GB` shard 2) and `UD-IQ2_XS` (`23 GB`: `13 GB` shard 1 + `11 GB` shard 2) share a **byte-identical 11.52 GB Per-Layer Embeddings (PLE) shard 2**, so storing both quantizations only requires downloading shard 1 per quantization.

---

## 3. KV Cache & Context Window Engineering

Because only full-attention layers allocate growing KV caches, both engines stay compact at 256K–512K context using different mechanisms:

- **Basalt-Ampere Paged Elastic KV (`kv: fp16`, `kv-resident: 20480`):** Keeps exact **FP16 KV** in GPU VRAM for up to `20,480` tokens (`0.5/0.9 GiB` ceiling at 256K), paging older cold KV pages seamlessly to host RAM beyond 20K without compressing attention keys/values. Keeping `kv=fp16` + `--dense-q8-0` raised `EXL3 3.65bpw` from `74/77` (`int8` KV, `Q6_K` dense) to **`75/77 (97.4%)`** at 64K and **`74/77 (96.1%, 15/15 code)`** at full 256K. Also uses `--vision dynamic` (borrowing expert slots transiently during image reads, `0 MiB` standing VRAM).
- **PolyStrata BasinKV (`--basinkv --basinkv-resident 8192`):** Keeps an exact **FP16 hot slab** of up to 8,192 tokens on GPU (`4 sink + 496 sparse + 12 local`, `B=16`, `cap=8`) indexed via **QuEST** (`alpha=0.25, beta=0.10`), while storing full cold history in **`int8` pinned host RAM** (`UVA=on`).
  - **256K context (`r8k`):** `356.6 MiB` GPU (`hot 176.0 + idx 178.8 + meta 1.8`) + `2,860 MiB` pinned RAM.
  - **512K context (`r8k`):** `536.9 MiB` GPU (`hot 176.0 + idx 357.5 + meta 3.3`) + `5,720 MiB` pinned RAM.
- **PolyStrata Dense Quantized KV (`--kv q8_0`):** Exact dense 8-bit KV at `544 bytes/row`—measured at **128K** on `UD-IQ2_XS` (`4,421` experts in VRAM, `1,154–1,181 tok/s` 63.4K prefill).

### Three-Tier Memory Footprints (256K Production Setups)

#### Production Engine: Basalt-Ampere (`EXL3 3.65bpw Q8`, 256K Paged `fp16` KV)

In our active Basalt-Ampere setup, **`2,653` EXL3 3.65bpw hot experts** plus `Q8_0` dense weights, `hc8`, and DFlash 2 GPU lanes occupy **`5.8 GiB`** in VRAM alongside **`0.5–0.9 GiB`** elastic paged `fp16` KV (`kv-resident=20480`) and **`384 MiB`** CUDA reserve (`7,509 MiB` peak); **`13.36 GiB`** of EXL3 experts stay page-locked in DDR RAM (`10.3 GiB` placed + full pool for `pool=15` AVX-2 CPU threads) so decode does **`0.0%` PCIe expert transfers** and **`0` SSD expert reads**; and the **`23.4 GiB` `Q8_0` n-gram table** streams on demand from the NVMe SSD via `--ple-io direct`.

![Basalt-Ampere 3-tier VRAM, RAM, and NVMe SSD allocation for EXL3 3.65bpw Q8 at 256K FP16 KV](docs/images/basalt-memory-allocation.svg)

#### Reference PolyStrata Footprint (`UD-IQ4_XS`, 256K BasinKV `r8k`)

In the tuned PolyStrata setup, **2,319 hot experts** (`3,780 MiB`) plus **`356.6 MiB` BasinKV GPU tier** and **`384 MiB` CUDA reserve** sit in the 8 GB RTX 3060 Ti; **8,177 cold experts** (`9,160` pinned slots in `14.8 GiB`), **`2,860 MiB` `int8` BasinKV reserve**, and **`8,192 MiB` conversation cache** stay pinned in DDR RAM; while NVMe feeds Shard 1 (`20.52 GB`) once at startup (`4.6–6.5 s`) and maps Shard 2 (`11.52 GB` PLE) via the OS page cache.

![PolyStrata 3-tier VRAM, RAM, and NVMe SSD allocation for UD-IQ4_XS 256K BasinKV r8k](docs/images/vram-ram-ssd-allocation.svg)

### Why `--basinkv-resident 8192` Beats Default `2048` (PolyStrata)

Long `<think>` chains on competition math routinely span 3,000–8,100 tokens. Raising `--basinkv-resident` from `2048` to **`8192`** costs only **`+132 MiB` VRAM** (~67 fewer cached experts), keeps the entire reasoning trace in exact FP16 on GPU with zero PCIe KV fetch, and lifted `UD-IQ4_XS` on `qa3.py` from **`12/14` (85.7%)** to **`14/14` (100%)**.

> **Configuration trap (`"answer_room": true`):** Disabling PolyStrata's default `"answer_room": true` let greedy (`temperature=0`) runs on hard problems loop until `max_tokens=10000` and terminate with `finish_reason="length"` and empty `content=""` (dropping `qa3` from `14/14` to `11/14`). Keep `answer_room` enabled (default).

---

## 4. Quality Evaluation Methodology (77-Question Suite + Long-Context Retrieval)

Every configuration was graded with a **deterministic 77-question suite** (`temperature=0`, programmatic ground truth + isolated Python execution) across 3 escalating difficulty tiers, plus cache-bypassed needle retrieval (`benchmarks/`):

| Suite | Items | `max_tokens` | Categories | Verification Method & Representative Tasks |
|---|---:|---:|---|---|
| [`benchmarks/qa.py`](benchmarks/qa.py) (**Core**) | 24 | 6,000 | `math` (6), `code` (5), `logic` (4), `know` (4), `instr` (3), `reason` (2) | Exact numeric/regex grading + isolated `python -I` execution (`is_palindrome`, `roman_to_int`, `merge_intervals`, `two_sum`), strict JSON schema & format rules, CRT traps (5 machines, lily pad), factual/translation checks. |
| [`benchmarks/qa2.py`](benchmarks/qa2.py) (**Hard**) | 39 | 8,000 | `math` (12), `code` (10), `reason` (7), `logic` (6), `instr` (4) | Programmatically computed/brute-forced ground truth: `7^2025 mod 100`, Catalan paths, derangements, CRT counting up to 100K, 5-person seating CSP, 3L/5L jug BFS, Bayes' theorem, 7-word no-`'e'` lipogram, and **10 unit-tested Python algorithms** (`length_of_lis` incl. 3,000-element test, `edit_distance`, recursive-descent `eval_expr`, `coin_change`, `n_queens`, `word_break`, `max_product_subarray`, `spiral_order`, `LRUCache`, `trap`). |
| [`benchmarks/qa3.py`](benchmarks/qa3.py) (**xhard**) | 14 | 10,000 | `xhard` (14) | Competition combinatorics & number theory stressing 1,500–8,100-token `<think>` chains: trailing zeros of `1000!` in base 12, 4-colorings of a hexagon, `∑n` where `φ(n)=24`, spanning trees of `K(4,5)`, expected coin flips for `HTHT`, distinct partitions of 30, Stirling cycles, `3^(3^(3^3)) mod 1000`, Gauss circle (`r=15`), `4×6` domino bitmask DP, square-free integers ≤ 100,000, Josephus `J(100,7)`. |
| [`benchmarks/pf.py`](benchmarks/pf.py) + Long Needle | 5 + 2 | 1,500 | Needle & Cold Prefill | Fresh unique prefix seeds (conversation cache hit = `0`) with a hidden 5-digit secret at 10% depth across **3× 8.7K**, **2× 63.4K**, plus extended PolyStrata stress tests at **117,446 tokens** (128K dense) and **310,473 tokens** (512K BasinKV). |

### Per-Category Accuracy Breakdown (77 Questions, `temperature=0`, Tuned `effort=low`)

| Domain | Questions | Remote Q4 Ref | Basalt `EXL3 3.65 Q8` (64K / 256K) | PolyStrata `poly.14` `GSQ-RCO IQ3_XXS` | PolyStrata `poly.14` `UD-IQ4_XS` |
|---|---:|---:|---:|---:|---:|
| `code` (execution-tested Python) | 15 | 15/15 (100%) | **15/15 (100%)** | **15/15 (100%)** | **15/15 (100%)** |
| `math` (algebra, NT, combinatorics) | 18 | 18/18 (100%) | **18/18 (100%)** | **18/18 (100%)** | **18/18 (100%)** |
| `reason` (Bayes, CRT traps) | 9 | 9/9 (100%) | **9/9 (100%)** | **9/9 (100%)** | **9/9 (100%)** |
| `instr` (JSON, lipogram, format) | 7 | 7/7 (100%) | **7/7 (100%)** | **7/7 (100%)** | **7/7 (100%)** |
| `logic` (puzzles, CSP, BFS) | 10 | 9/10 (90.0%) | **10/10** (64K) · 9/10 (256K) | **10/10 (100%)** | **10/10 (100%)** |
| `know` (factual, EN→FR, grammar) | 4 | 3/4 (75.0%) | 3/4 (75.0%) | 3/4 (75.0%) | 3/4 (75.0%) |
| `xhard` (2K–8K `<think>` math) | 14 | 13/14 (92.9%) | **13/14 (92.9%)** | **13/14 (92.9%)** | 12/14 (85.7%) |
| **Combined 77-Question Total** | **77** | **74/77 (96.1%)** | **75/77 (97.4%) · 74/77 (96.1%)** | **75/77 (97.4%)** | **74/77 (96.1%)** |

---

## 5. Quantizations & Engines Benchmarked (Apples-to-Apples at 130 W)

![130 W apples-to-apples benchmark comparison across Basalt-Ampere and PolyStrata poly.14](docs/images/quantization-benchmarks.svg)

All runs in the primary matrix below were executed on the **exact same final thermal configuration**: RTX 3060 Ti at **130 W**, Core i7-13700K at **PL1 125 W / PL2 135 W / 5.0 GHz**, `vram-reserve-mib: 384`, iGPU display offload:

| Engine & Configuration | Context | KV Mode | VRAM Experts | 77q Score (`code`) | Agg Decode | `qa3` Decode | 8.7K Prefill | 63.4K Prefill | Max Temp |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| **Basalt `EXL3 3.65 Q8` (`low`) [PROD]** | **256K** | **Paged `fp16` (`kv-resident=20480`)** | **2,653** | **74/77 (96.1% · `15/15`)** | **142.3 tok/s** | **164.8 tok/s** | **2,296–2,315** | **2,191–2,198 (`28.8 s`)** | **79 °C** |
| Basalt `EXL3 3.65 Q8` (`low`, Combo A) | 64K | Elastic `fp16` | 2,919 | **75/77 (97.4% · `15/15`)** | **144.6 tok/s** | **169.3 tok/s** | 2,340–2,363 | 2,107–2,129 | **79 °C** |
| Basalt `EXL3 3.65` (`Q6_K` dense, `IQ4_NL` n-gram, `low`) | 64K | Elastic `int8` | 2,948 | 74/77 (96.1% · `15/15`) | 143.0 tok/s | 163.7 tok/s | 2,128–2,344 | 2,314–2,331 | 79 °C |
| Basalt `EXL3 4.17 Q8` (`low`, Combo B) | 64K | Elastic `fp16` | 2,553 | 73/77 (94.8% · `15/15`) | 129.8 tok/s | 151.1 tok/s | 1,935–2,280 | 2,130–2,154 | 79 °C |
| Basalt `UD-Q3_K_XL` (`low`, tail OFF L0–23) | 64K | Elastic `int8` | 2,676 | 72/77 (93.5% · `15/15`) | 108.4 tok/s | 123.0 tok/s | 2,056–3,015 | **2,891–2,912 (`21.8 s`)** | 87 °C |
| Basalt `UD-IQ4_XS` (`low`, 40/40 tail ON) | 64K | Elastic `int8` | 2,644 | 69/77 (89.6% · `12/15`) | 130.9 tok/s | 144.9 tok/s | 2,394–2,806 | 2,777–2,806 | 87 °C |
| Basalt `GSQ-RCO IQ3_XXS` (`low`, tail OFF) | 64K | Elastic `q4_0` | 4,080 | 72/77 (93.5% · `14/15`) | 119.9 tok/s | 130.6 tok/s | 2,341–2,350 | 2,388–2,389 | 81 °C |
| Basalt `GSQ-RCO IQ3_XXS` (`high`, tail OFF) | 64K | Elastic `q4_0` | 4,077 | 72/77 (93.5% · `14/15`) | 122.5 tok/s | 133.5 tok/s | — | — | 81 °C |
| PolyStrata `poly.14` `GSQ-RCO IQ3_XXS` (`low`) | 256K | BasinKV `r8k` | 4,082 | **75/77 (97.4% · `15/15`)** | 135.7 tok/s | 145.3 tok/s | 1,932–2,010 | 1,109–1,122 (`56.5 s`) | 81 °C |
| PolyStrata `poly.14` `UD-IQ4_XS` (`low`) | 256K | BasinKV `r8k` | 2,319 | 74/77 (96.1% · `15/15`) | 101.7 tok/s | 105.6 tok/s | 1,721–1,760 | 1,072–1,090 | 79 °C |

*Additional Basalt screening note:* `LuceQwen4-35B-Fast` (`UD-Q4_K_XL`, `high`, `qa3` screen) scored `12/14` at `140.1 tok/s` (`81.9%` DFlash acceptance), behind `EXL3 3.65bpw Q8` (`13/14`, `164.8–169.3 tok/s`).

### Key Takeaways from the Apples-to-Apples Matrix

1. **Basalt-Ampere `EXL3 3.65bpw Q8` (Combo A) is the clear overall winner:** At **256K exact `fp16` paged KV**, it delivers **142.3 tok/s aggregate decode** (`164.8 tok/s` on `qa3`), **`2,191–2,198 tok/s` 63.4K cold prefill (`28.8 s`, 2× faster than PolyStrata)**, `15/15` execution-tested Python coding accuracy, and `79 °C` peak GPU temperature.
2. **Why `EXL3 3.65bpw Q8` (Combo A) beat `EXL3 4.17bpw Q8` (Combo B):** Higher bpw shrinks the GPU expert cache from `2,919` to `2,553` (`-12.5%` experts, `74.9%` vs. `80.1%` hit rate) and increases CPU AVX-2 miss cost—dropping decode by `-10.2%` (`144.6 → 129.8 tok/s`) with no quality advantage (`75/77` vs. `73/77`).
3. **Why upgrading dense + n-gram to `Q8_0` + `fp16` KV mattered:** Keeping `EXL3 3.65bpw` experts while moving from `Q6_K` dense / `IQ4_NL` n-gram / `int8` KV to `Q8_0` dense + `Q8_0` n-gram + `fp16` KV lifted 64K accuracy from `74/77` to **`75/77`**, improved `qa2` (`38/39 → 39/39`) and `code` decode (`117.6 → 122.8 tok/s`), and pushed `qa3` decode from `163.7` to `169.3 tok/s`.
4. **Basalt-Ampere vs. PolyStrata `poly.14` at 256K (`130 W`):**
   - **Prefill (63.4K):** Basalt `EXL3 3.65 Q8` is **~2.0× faster** (`2,195 tok/s` / `28.8 s` vs. `1,116 tok/s` / `56.5 s` on `GSQ-RCO` and `1,081 tok/s` on `UD-IQ4_XS`).
   - **Decode (`qa3`):** Basalt `EXL3 3.65 Q8` leads by **`+13.4%`** (`164.8` vs. `145.3 tok/s`) over `GSQ-RCO` and **`+56.1%`** over `UD-IQ4_XS` (`105.6 tok/s`).
   - **KV Fidelity:** Basalt stores full **uncompressed `fp16` KV** (paged with 20K GPU resident), whereas PolyStrata uses sparse `int8` BasinKV above 8,192 tokens.
   - **Where PolyStrata still shines:** **512K ultra-long context** and `GSQ-RCO IQ3_XXS` (which lacks Basalt `DM_PAIRS` tail support on `sm_86` but runs natively at `135.7 tok/s` / `75/77` on PolyStrata).

### Historical PolyStrata Runs (Pre-Thermal-Fix Baseline & 512K Extreme Context)

For completeness, our earlier pre-tuning PolyStrata runs established `UD-IQ2_XS` long-context scaling (prior to GPU `130 W` and CPU `125 W` tuning):

| Configuration (Pre-Tuning) | Context | KV Mode | VRAM Experts | Suite Score | Decode (tok/s) | 8.7K Prefill | 63.4K Prefill |
|---|---:|---|---:|---|---:|---:|---:|
| PolyStrata `UD-IQ4_XS` 256K `r2k` (150 W) | 256K | BasinKV `r2k` | 2,386 | 73/77 (94.8%) | 97.1 | 1,407–1,445 | 980–984 |
| PolyStrata `UD-IQ4_XS` 256K `r8k` (150 W) | 256K | BasinKV `r8k` | 2,319 | `qa3` 14/14 | 96.7 | — | — |
| PolyStrata `UD-IQ2_XS` Test 1 (256K) | 256K | BasinKV `r8k` | 4,123 | 73/77 (94.8%) | 98.3 | 1,539–1,556 | 998–1,002 |
| PolyStrata `UD-IQ2_XS` Test 2 (128K Dense) | 128K | Dense `Q8_0` | 4,421 | `qa` 23/24 · `qa3` 10/14 | 94.9 / 99.8 | 1,316–1,339 | 1,154–1,181 |
| PolyStrata `UD-IQ2_XS` Test 3 (512K) | 512K | BasinKV `r8k` | 3,920 | `qa` 23/24 (95.8%) | 90.5 / **101.0**† | 1,679–1,692 | 1,040–1,047 |

- **117,446-token dense needle (`UD-IQ2_XS` Test 2):** `PASS`, `1,036 tok/s` prefill, `85.6 tok/s` decode.
- **310,473-token cold needle (`UD-IQ2_XS` Test 3):** `PASS`, `392 tok/s` prefill (`791.6 s`), **`101.0 tok/s` decode**†, `7,458 MiB` VRAM, `25 GiB` RAM used (`35 GiB` free).

---

## 6. GPU Thermal Throttling Discovery: Why 130 W Beat 150 W

At `150 W`, sustained prefill and long decode runs pushed the RTX 3060 Ti to **89–90 °C**—above Ampere's **83 °C** thermal target—causing sawtooth thermal throttling (real draw sagged to ~140 W). Lowering the power cap to **130 W** eliminated throttling completely, kept clocks locked at `1,504–1,539 MHz`, and delivered **higher throughput on every single metric**:

![RTX 3060 Ti power limit sweep comparing 150 W, 130 W, and 120 W](docs/images/gpu-power-sweep.svg)

| Metric | 150 W *(Throttled)* | **130 W *(Optimal)*** | 120 W *(Coolest)* | 120 W vs. 130 W |
|---|---:|---:|---:|---:|
| `qa3.py` Decode | 96.7 tok/s | **98.6 tok/s** | 95.8 tok/s | -2.9% |
| `pf.py` 8.7K Prefill | 1,407–1,445 tok/s | **1,721–1,760 tok/s** | 1,637–1,683 tok/s | -4.6% |
| `pf.py` 63.4K Prefill | 980–984 tok/s | **1,072–1,074 tok/s** | 1,008–1,021 tok/s | -5.5% |
| GPU Temp (`qa3` max / avg) | 90 °C / — | **79 °C / 74.8 °C** | 74 °C / 70.9 °C | -5 °C / -3.9 °C |
| GPU Temp (`pf` max / avg) | 89 °C / — | **79 °C / 75.8 °C** | 75 °C / 72.9 °C | -4 °C / -2.9 °C |
| GPU Avg Clock (`qa3` / `pf`) | Throttled | **1,504 / 1,539 MHz** | 1,446 / 1,451 MHz | -58 / -88 MHz |
| GPU Avg Power (`qa3` / `pf`) | ~140 W *(throttled)* | 128.7 / 128.7 W | 119.1 / 118.9 W | -9.7 W |

---

## 7. CPU Thermal Throttling & the Linux `thermald` Pitfall

Auditing `/sys/devices/system/cpu/cpu*/thermal_throttle/*` on the Core i7-13700K revealed **`5,291` package throttle events (`10.4 s`)** in just 4 hours of uptime—**92% (`4,900` events, `9.4 s`) on a single Turbo Boost Max 3.0 favored P-core (`Core 20`)** spiking to `5.4 GHz` / `90–100 °C` under stock `PL1 = PL2 = 253 W` (despite updated microcode `0x00000133`).

1. **Single-core fix:** Capping P-cores (`cpu0..15`) to **`5.0 GHz`** dropped 100% pinned single-thread stress on `Core 20` from **90–100 °C** to **66–70 °C** (`0` throttle events, locked `5,000 MHz`).
2. **All-core fix & `thermald` gotcha:** Writing `PL1 = 125 W` at runtime was silently **overwritten back to `253 W` by `thermald`**, which caches the boot-time `PL1` as its ceiling and oscillates `PL1` under load (`4.6 GHz ↔ 3.88 GHz`). Ordering [`configs/cpu-power-limit.service`](configs/cpu-power-limit.service) with **`Before=thermald.service`** (and re-running on wake from suspend/hibernate) plus setting **`PL2 = 135 W`** fixed both issues permanently.

---

## 8. Validation: 90-Second Combined CPU + GPU Stress Test (~255 W)

Simultaneous 63.4K prefill on the RTX 3060 Ti (`130 W`) + 24-thread SHA-256 on the i7-13700K (`125 W` at `nice -n 19`) for 90 seconds:

![90-second combined 255 W CPU and GPU thermal timeline](docs/images/combined-stress-timeline.svg)

| Metric | Min | Mean | Max | Steady State (Last 9 s) |
|---|---:|---:|---:|---:|
| **GPU Temp** | 59.0 °C | **69.9 °C** | **76.0 °C** | 75.3 °C (fan 86%) |
| **GPU Power / Clock** | 72.8 W / 1,455 MHz | 127.4 W / **1,537 MHz** | 130.0 W / 1,905 MHz | 129.7 W / 1,510 MHz |
| **CPU Package / Hot Core** | 74.0 °C | **86.5 °C** | **89.0 °C** | 87.0 °C |
| **CPU P-cores / E-cores** | 4,269 / 3,400 MHz | **4,346 / 3,407 MHz** | 4,422 / 3,500 MHz | 4,364 / 3,467 MHz |
| **CPU Throttle Events** | — | — | **+0 (`0 ms`)** | RAPL held `125 W / 135 W` |
| **63,362-Token Prefill** | — | — | **`1,090 tok/s` (`58.1 s`)** | Needle retrieved `OK` (+11% vs. 150 W) |

---

## 9. Quick Start: Applying the Persistent Power Limits & Engine Configs

```bash
sudo cp configs/nvidia-power-limit.service /etc/systemd/system/
sudo cp configs/cpu-power-limit.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now nvidia-power-limit.service cpu-power-limit.service
sudo systemctl restart thermald
```

### Primary Production Setup — Basalt-Ampere (`EXL3 3.65bpw Q8`, 256K `fp16` KV)

Build [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) for `sm_86`, convert the EXL3 3.65bpw pack using **`--dense-q8-0`** and **`--ngram-from-base`** (against the base BF16 Qwen4 checkpoint so n-gram rows match Basalt's 160-wide layout), then serve [`configs/basalt-qwen4-exl3-365-q8-256k.json`](configs/basalt-qwen4-exl3-365-q8-256k.json) on port `8091`:

```bash
python3 tools/convert/convert.py \
  --exl3 /path/to/Qwen4-35B-A3B-EXL3-3.65bpw \
  --ngram-from-base /path/to/Qwen4-35B-A3B \
  --dense-q8-0 \
  --out /path/to/models/Qwen4-35B-A3B-EXL3-3.65-Q8.basalt

bin/basalt serve --config configs/basalt-qwen4-exl3-365-q8-256k.json
```

### Alternative Setup — PolyStrata `v0.2.20-poly.14` (`GSQ-RCO IQ3_XXS`, 256K BasinKV `r8k`)

Adapt the paths in [`configs/strata-qwen4-gsq-iq3_xxs-low.json`](configs/strata-qwen4-gsq-iq3_xxs-low.json) (or [`configs/strata-qwen4-ud-iq4_xs.json`](configs/strata-qwen4-ud-iq4_xs.json) / 512K `UD-IQ2_XS`), and run the benchmark scripts in [`benchmarks/`](benchmarks/) against `http://127.0.0.1:8091`:

```bash
python3 benchmarks/qa.py  run1 http://127.0.0.1:8091 qa.json
python3 benchmarks/qa2.py run1 http://127.0.0.1:8091 qa2.json
python3 benchmarks/qa3.py run1 http://127.0.0.1:8091 qa3.json
python3 benchmarks/pf.py
```

---

## 10. Conclusion

Arriving at this configuration was an iterative, measurement-driven engineering progression:

1. **Reclaiming VRAM first:** Moving the Linux desktop compositor to the Intel UHD 770 iGPU freed the RTX 3060 Ti down to `78–82 MiB` idle, creating enough headroom for 256K context with high-precision weights and a `384 MiB` CUDA reserve.
2. **Eliminating hidden thermal bottlenecks:** Power-capping the RTX 3060 Ti to `130 W` and taming the Core i7-13700K to `PL1 125 W / PL2 135 W / 5.0 GHz` (ordered `Before=thermald.service`) eliminated sawtooth throttling on both chips and made every subsequent benchmark apples-to-apples and faster.
3. **Evolving the engine and quantization stack:** Progressing from `llama.cpp` → `Strata` → **PolyStrata `poly.14`** (`135.7 tok/s` / `75/77` with `GSQ-RCO IQ3_XXS`) → **Basalt-Ampere (`EXL3 3.65bpw Q8`, `256K` paged `fp16` KV)** jumped 63.4K cold prefill from `~1,080–1,116 tok/s` to **`2,191–2,198 tok/s` (`28.8 s`)** and decode to **`142.3 tok/s` agg (`164.8 tok/s` `qa3`)** while maintaining **`15/15` execution-tested Python coding accuracy** and **`74–75/77` overall quality**.

Running Qwen4-35B locally on an 8 GB RTX 3060 Ti with genuine long-context responsiveness and programming reliability is now firmly practical—even though assembling the balanced system around the GPU (fast multi-core CPU, 64 GB RAM, PCIe 4.0 NVMe storage, and disciplined cooling) remains a meaningful hardware investment.
