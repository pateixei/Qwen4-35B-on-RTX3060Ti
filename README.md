# How to Run Qwen4-35B on an RTX 3060 Ti (8 GB VRAM) at 98.6 tok/s Decode and 1,070+ tok/s Prefill

> **Full self-contained HTML article:** [`docs/index.html`](docs/index.html) (offline-ready, light/dark mode, print-to-PDF ready)

A reproducible systems-engineering deep dive into running **Qwen4-35B-A3B** (35B total parameters, ~3B active per token, 30 GB on disk in `UD-IQ4_XS`) locally on an **8 GB NVIDIA GeForce RTX 3060 Ti** at **256K–512K context**—covering **PolyStrata** (`strata-poly`), **BasinKV vs. dense `Q8_0` KV caching**, a **77-question deterministic quality benchmark suite**, quantization trade-offs (`UD-IQ4_XS` vs. `UD-IQ2_XS`), and the **GPU/CPU thermal throttling discovery** that made lowering power *faster* than stock.

| Headline Metric | Result | Context / Notes |
|---|---:|---|
| **Sustained Decode (`UD-IQ4_XS`)** | **98.6 tok/s** | 256K BasinKV (`r8k`) at 130 W · `96.7 tok/s` & `14/14` on `xhard` |
| **63.4K Cold Prefill** | **1,074–1,090 tok/s** | `58.1–59.0 s` for 63K tokens (`1,760 tok/s` at 8.7K) |
| **Max Verified Needle Retrieval** | **310,473 tokens** | 512K BasinKV (`UD-IQ2_XS`), **101.0 tok/s** decode at 310K |
| **77-Question Quality Suite** | **73/77 → 75/77\*** | `15/15` execution-tested Python code, `18/18` math, `14/14` `xhard` (`r8k`) |
| **Thermal Throttling (Tuned)** | **0 events** | GPU `76–79 °C` (`130 W`) · CPU `87–89 °C` (`125 W`) under `255 W` combined load |

---

## Repository Layout

```text
.
├── README.md                              # Complete technical write-up
├── docs/
│   ├── index.html                         # Self-contained HTML version of the full article
│   └── images/
│       ├── memory-architecture.svg        # Figure 1: 8 GB VRAM + PCIe 4.0 + 64 GB RAM layout
│       ├── gpu-power-sweep.svg            # Figure 2: 150 W vs 130 W vs 120 W GPU telemetry
│       └── combined-stress-timeline.svg   # Figure 3: 90 s combined 255 W thermal timeline
├── configs/
│   ├── strata-qwen4-ud-iq4_xs.json        # Daily-driver 256K BasinKV (r8k) config
│   ├── strata-qwen4-ud-iq2_xs-128k-q8.json # 128K dense Q8_0 KV config
│   ├── strata-qwen4-ud-iq2_xs-512k-r8k.json # 512K BasinKV (r8k) config
│   ├── nvidia-power-limit.service         # Persistent 130 W RTX 3060 Ti systemd unit
│   └── cpu-power-limit.service            # Persistent 125 W/135 W + 5.0 GHz CPU systemd unit
└── benchmarks/
    ├── qa.py                              # 24-question core suite (6 domains)
    ├── qa2.py                             # 39-question hard suite (5 domains, unit-tested Python)
    ├── qa3.py                             # 14-question xhard competition math suite
    └── pf.py                              # Cache-bypassed 8.7K & 63.4K needle/prefill benchmark
```

---

## 1. Test System

PCIe-streamed MoE inference depends on the entire memory hierarchy—VRAM hit rate, PCIe host-to-device bandwidth, pinned host RAM capacity, and NVMe load speed:

| Component | Specification |
|---|---|
| **CPU** | Intel Core i7-13700K (16 cores: 8 P-cores + 8 E-cores, 24 threads; stock boost 5.4 GHz, stock PL1/PL2 = 253 W) |
| **Compute GPU** | NVIDIA GeForce RTX 3060 Ti 8 GB GDDR6 (`sm_86`, PCIe Gen4 x16 — measured **23.4–23.6 GB/s** pinned H2D DMA, 83 °C thermal target) |
| **Desktop Offload (iGPU)** | Intel UHD Graphics 770 driving the Linux desktop compositor, leaving the RTX 3060 Ti at **78 MiB / 8,192 MiB** idle |
| **System RAM** | 64 GB (`61 GiB` usable) — holds pinned host experts (`7.4–14.8 GiB`), BasinKV pinned `int8` slab (`2.86–5.72 GiB`), and conversation cache (`8 GiB` auto) |
| **Storage** | 2× Samsung 980 PRO 1 TB NVMe SSDs (PCIe 4.0) — model startup in `1.7–6.5 s` |
| **OS & Engine** | Ubuntu 26.04.1 LTS · Kernel `7.0.0-48-generic` · NVIDIA driver `595.112.07` (CUDA 13) · PolyStrata `v0.2.20-poly.11` / `strata-poly 0.1.66` |

> **Why iGPU desktop offload is critical on 8 GB GPUs:** Every 500 MiB occupied by desktop compositors or browser surfaces directly evicts ~300–500 cached MoE experts from VRAM. Keeping the RTX 3060 Ti compute-only (`78 MiB` idle) unlocked `UD-IQ4_XS` with a 256K BasinKV cache and an 8,192-token FP16 hot slab.

---

## 2. Engine Architecture: How PolyStrata Fits 35B into 8 GB VRAM

Before settling on **PolyStrata**, we ran earlier tests with **[llama.cpp](https://github.com/ggml-org/llama.cpp)** and upstream **[Strata](https://github.com/Niko1221/Strata)**. We ultimately chose **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** (by `simplexai-labs`, built on Strata by `Niko1221`) because of the compelling throughput and 8 GB VRAM efficiency numbers declared by the project—particularly its profile-guided expert caching, pipelined PCIe staging, and tiered BasinKV attention. Full credit goes to the PolyStrata and Strata maintainers for making this class of model practical on 8 GB consumer GPUs.

**Qwen4-35B-A3B** (`qwen4exp`) combines two architectural properties that make 8 GB execution viable:

1. **Sparse MoE with power-law expert locality:** 10,496 routed experts across 40 MoE layers (~3B active parameters/token). A precomputed `--expert-profile` places the hottest experts in VRAM (`--vram-pool`) and pins the remaining experts in page-locked host RAM.
2. **Hybrid Gated DeltaNet (GDN) + Attention:** Only **11 layers** use full softmax attention requiring a growing KV cache; all other layers use chunked Gated DeltaNet (`STRATA_GDN_MMA` with sigmoid gating) with fixed-size recurrent state.

During decode, PolyStrata routes on the host (`40 round trips × 9 µs = 0.34 ms`) and overlaps missed-expert PCIe DMA transfers (`122.8 MiB/tok` at `23.6 GB/s` = `5.46 ms` for `UD-IQ4_XS`, or `~59–63 MiB/tok` = `2.64–2.84 ms` for `UD-IQ2_XS`) via `--stage-ring 1 --stage-next 1`.

![Memory and PCIe streaming architecture for Qwen4-35B on RTX 3060 Ti](docs/images/memory-architecture.svg)

### Why `--vram-reserve-mib 384` Is Still Required on a Dedicated GPU

Even with zero desktop surfaces on the RTX 3060 Ti, CUDA runtime allocations (`cudaGraphInstantiate`, cuBLAS/cublasLt workspaces, and long-prefill scratch buffers) occur outside PolyStrata's arena. Real engine logs during 63.4K prefills prove the `VRAM pressure guard` actively triggers near the 384 MiB waterline to prevent OOM:

```text
strata-poly: VRAM pool: 3780 MiB claimed for the run (the card had 4164 MiB free; margin left outside it 384 MiB)
strata-poly: loaded in 6.5 s; 2319 of 10496 routed experts in VRAM (3.7 GiB), 17 CPU threads
strata-poly: VRAM pressure guard: dxgi=0/0 MiB cuda_free=352 MiB -> arena=3748 MiB vpool=0 MiB released=32 MiB
strata-poly: the expert cache 2319 -> 2303 experts (3.66 GiB) for the VRAM free now, 384 MiB left
```

### Shared PLE Shard Note

Both `UD-IQ4_XS` (`30 GB`: `20 GB` shard 1 + `11 GB` shard 2) and `UD-IQ2_XS` (`23 GB`: `13 GB` shard 1 + `11 GB` shard 2) share a **byte-identical 11.52 GB Per-Layer Embeddings (PLE) shard 2**, so storing both quantizations only requires downloading shard 1 per quantization.

---

## 3. KV Cache & Context Window Engineering

Because only **11 layers** require a KV cache, PolyStrata supports two complementary regimes on 8 GB VRAM:

- **BasinKV (`--basinkv --basinkv-resident 8192`):** Keeps an exact **FP16 hot slab** of up to 8,192 tokens on the GPU (`4 sink + 496 sparse + 12 local`, block size `B=16`, `cap=8`) indexed via **QuEST** (`alpha=0.25, beta=0.10`), while storing full cold history in **`int8` pinned host RAM** (`UVA=on`).
  - **256K context (`r8k`):** `356.6 MiB` GPU (`hot 176.0 + idx 178.8 + meta 1.8`) + `2,860 MiB` pinned RAM.
  - **512K context (`r8k`):** `536.9 MiB` GPU (`hot 176.0 + idx 357.5 + meta 3.3`) + `5,720 MiB` pinned RAM.
- **Dense Quantized KV (`--kv q8_0`):** Exact dense 8-bit KV at `544 bytes/row` with no sparse selection overhead—ideal at **128K** on `UD-IQ2_XS` (`4,421` experts in VRAM, `1,154–1,181 tok/s` 63.4K prefill).

### Why `--basinkv-resident 8192` Beats Default `2048`

Long `<think>` chains on competition math routinely span 3,000–8,100 tokens. Raising `--basinkv-resident` from `2048` to **`8192`** costs only **`+132 MiB` VRAM** (~67 fewer cached experts), keeps the entire reasoning trace in exact FP16 on GPU with zero PCIe KV fetch, and lifted `UD-IQ4_XS` on `qa3.py` from **`12/14` (85.7%)** to **`14/14` (100%)**.

> **Configuration trap (`"answer_room": true`):** Disabling PolyStrata's default `"answer_room": true` let greedy (`temperature=0`) runs on hard problems loop until `max_tokens=10000` and terminate with `finish_reason="length"` and empty `content=""` (dropping `qa3` from `14/14` to `11/14`). Keep `answer_room` enabled (default).

---

## 4. Quality Evaluation Methodology (77-Question Suite + Long-Context Retrieval)

To verify that quantization and sparse KV caching do not silently degrade reasoning, coding, or instruction following, every configuration was graded with a **deterministic 77-question suite** (`temperature=0`, programmatic ground truth + isolated Python execution) across 3 escalating difficulty tiers, plus cache-bypassed needle retrieval (`benchmarks/`):

| Suite | Items | `max_tokens` | Categories | Verification Method & Representative Tasks |
|---|---:|---:|---|---|
| [`benchmarks/qa.py`](benchmarks/qa.py) (**Core**) | 24 | 6,000 | `math` (6), `code` (5), `logic` (4), `know` (4), `instr` (3), `reason` (2) | Exact numeric/regex grading + isolated `python -I` execution (`is_palindrome`, `roman_to_int`, `merge_intervals`, `two_sum`), strict JSON schema & format rules, CRT traps (5 machines, lily pad), factual/translation checks. |
| [`benchmarks/qa2.py`](benchmarks/qa2.py) (**Hard**) | 39 | 8,000 | `math` (12), `code` (10), `reason` (7), `logic` (6), `instr` (4) | Programmatically computed/brute-forced ground truth: `7^2025 mod 100`, Catalan paths, derangements, CRT counting up to 100K, 5-person seating CSP, 3L/5L jug BFS, Bayes' theorem, 7-word no-`'e'` lipogram, and **10 unit-tested Python algorithms** (`length_of_lis` incl. 3,000-element test, `edit_distance`, recursive-descent `eval_expr`, `coin_change`, `n_queens`, `word_break`, `max_product_subarray`, `spiral_order`, `LRUCache`, `trap`). |
| [`benchmarks/qa3.py`](benchmarks/qa3.py) (**xhard**) | 14 | 10,000 | `xhard` (14) | Competition combinatorics & number theory stressing 1,500–8,100-token `<think>` chains: trailing zeros of `1000!` in base 12, 4-colorings of a hexagon, `∑n` where `φ(n)=24`, spanning trees of `K(4,5)`, expected coin flips for `HTHT`, distinct partitions of 30, Stirling cycles, `3^(3^(3^3)) mod 1000`, Gauss circle (`r=15`), `4×6` domino bitmask DP, square-free integers ≤ 100,000, Josephus `J(100,7)`. |
| [`benchmarks/pf.py`](benchmarks/pf.py) + Long Needle | 5 + 2 | 1,500 | Needle & Cold Prefill | Fresh unique prefix seeds (conversation cache hit = `0`) with a hidden 5-digit secret at 10% depth across **3× 8.7K**, **2× 63.4K**, plus extended stress tests at **117,446 tokens** (128K dense) and **310,473 tokens** (512K BasinKV). |

### Per-Category Accuracy Breakdown (77 Questions, `temperature=0`)

| Domain | Questions | Remote Q4 Ref | `UD-IQ4_XS` (256K `r2k` → `r8k`) | `UD-IQ2_XS` (256K `r8k`) | `UD-IQ2_XS` (64K FP16) |
|---|---:|---:|---:|---:|---:|
| `code` (execution-tested Python) | 15 | 15/15 (100%) | **15/15 (100%)** | 14/15 (93.3%) | 15/15 (100%) |
| `math` (algebra, NT, combinatorics) | 18 | 18/18 (100%) | **18/18 (100%)** | 18/18 (100%) | 17/18 (94.4%) |
| `reason` (Bayes, CRT traps) | 9 | 9/9 (100%) | **9/9 (100%)** | 9/9 (100%) | 9/9 (100%) |
| `instr` (JSON, lipogram, format) | 7 | 7/7 (100%) | **7/7 (100%)** | 7/7 (100%) | 7/7 (100%) |
| `logic` (puzzles, CSP, BFS) | 10 | 9/10 (90.0%) | 9/10 (90.0%) | 9/10 (90.0%) | 9/10 (90.0%) |
| `know` (factual, EN→FR, grammar) | 4 | 3/4 (75.0%) | 3/4 (75.0%) | **4/4 (100%)** | 3/4 (75.0%) |
| `xhard` (2K–8K `<think>` math) | 14 | 13/14 (92.9%) | 12/14 (`r2k`) → **14/14 (`r8k`)**\* | 12/14 (85.7%) | 13/14 (92.9%) |
| **Combined 77-Question Total** | **77** | **74/77 (96.1%)** | **73/77 (`r2k`) · 75/77\* (`r8k`)** | **73/77 (94.8%)** | **73/77 (94.8%)** |

*\* On `UD-IQ4_XS`, the full 77-question run executed at `r2k` (`61/63` on `qa`+`qa2`, `12/14` on `qa3`); `r8k` was re-validated on `qa3` (where reasoning chains exceed 2,048 tokens), achieving `14/14` at 150 W and `13/14` at 130 W/120 W (missing only `#12` by off-by-one: `60793` vs. `60794` after 7,522 tokens).*

---

## 5. Quantizations & Context Scenarios Benchmarked

| Configuration | Context | KV Mode | VRAM Experts | Suite Score | Decode (tok/s) | 8.7K Prefill | 63.4K Prefill |
|---|---:|---|---:|---:|---:|---:|---:|
| `UD-IQ2_XS` (Legacy 64K) | 64K | Dense FP16 | — | 73/77 (94.8%) | 96.3 | — | — |
| `UD-IQ2_XS` (Legacy Q8) | 64K | Dense Q8_0 | — | 71/77 (92.2%) | 94.7 | — | — |
| Remote Q4 Reference | — | Cloud | All | 74/77 (96.1%) | 68.3 | — | — |
| `UD-IQ4_XS` 256K `r2k` (150 W) | 256K | BasinKV `r2k` | 2,386 | 73/77 (94.8%) | 97.1 | 1,407–1,445 | 980–984 |
| `UD-IQ4_XS` 256K `r8k` (150 W) | 256K | BasinKV `r8k` | 2,319 | **`qa3` 14/14 (100%)** | 96.7 | — | — |
| **`UD-IQ4_XS` 256K `r8k` (130 W) [PROD]** | **256K** | **BasinKV `r8k`** | **2,319** | `qa3` 13/14 (92.9%) | **98.6** | **1,721–1,760** | **1,072–1,090** |
| `UD-IQ4_XS` 256K `r8k` (120 W) | 256K | BasinKV `r8k` | 2,319 | `qa3` 13/14 (92.9%) | 95.8 | 1,637–1,683 | 1,008–1,021 |
| `UD-IQ2_XS` Test 1 (256K) | 256K | BasinKV `r8k` | 4,123 | 73/77 (94.8%) | 98.3 | 1,539–1,556 | 998–1,002 |
| `UD-IQ2_XS` Test 2 (128K Dense) | 128K | Dense Q8_0 | 4,421 | `qa` 23/24 · `qa3` 10/14 | 94.9 / 99.8 | — | **1,154–1,181** |
| `UD-IQ2_XS` Test 3 (512K) | 512K | BasinKV `r8k` | 3,920 | `qa` 23/24 (95.8%) | 90.5 / **101.0**† | 1,679–1,692 | 1,040–1,047 |

- **117,446-token dense needle (`UD-IQ2_XS` Test 2):** `PASS`, `1,036 tok/s` prefill, `85.6 tok/s` decode.
- **310,473-token cold needle (`UD-IQ2_XS` Test 3):** `PASS`, `392 tok/s` prefill (`791.6 s`), **`101.0 tok/s` decode**†, `7,458 MiB` VRAM, `25 GiB` RAM used (`35 GiB` free).

> **Methodological Note (Thermal Conditions & Future Apples-to-Apples Re-run):** The runs in the table above were collected under **different thermal and power-limit configurations**. In particular, the earlier `UD-IQ4_XS` 150 W runs and all three `UD-IQ2_XS` scenarios were benchmarked *before* we discovered and fixed both GPU thermal throttling (`130 W`) and CPU `thermald`/RAPL throttling (`125 W / 135 W / 5.0 GHz`). We have not yet re-run a complete head-to-head comparison across all quantizations under the final tuned thermal configuration. In a future update, we plan to refresh this table with strictly apples-to-apples measurements—so the current quantization recommendation (`UD-IQ4_XS` vs. `UD-IQ2_XS`) should be treated as provisional and may change once every variant is evaluated on equal footing.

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

## 9. Quick Start: Applying the Persistent Power Limits

```bash
sudo cp configs/nvidia-power-limit.service /etc/systemd/system/
sudo cp configs/cpu-power-limit.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now nvidia-power-limit.service cpu-power-limit.service
sudo systemctl restart thermald
```

For PolyStrata, adapt the model and pack paths in [`configs/strata-qwen4-ud-iq4_xs.json`](configs/strata-qwen4-ud-iq4_xs.json) (or the 128K dense / 512K BasinKV variants for `UD-IQ2_XS`), and run the benchmark scripts in [`benchmarks/`](benchmarks/) against `http://127.0.0.1:8091`:

```bash
python3 benchmarks/qa.py  run1 http://127.0.0.1:8091 qa.json
python3 benchmarks/qa2.py run1 http://127.0.0.1:8091 qa2.json
python3 benchmarks/qa3.py run1 http://127.0.0.1:8091 qa3.json
python3 benchmarks/pf.py
```

---

## 10. Conclusion

Arriving at this configuration was an iterative, measurement-driven process rather than a single magic flag:

1. **Reclaiming VRAM first:** Moving the Linux desktop compositor to the Intel UHD 770 iGPU freed the RTX 3060 Ti down to `78 MiB` idle, unlocking enough headroom to step up from `UD-IQ2_XS` (64K) to `UD-IQ4_XS` (256K).
2. **Matching engine features to the model:** After earlier experiments with `llama.cpp` and `Strata`, adopting **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** with profile-guided expert caching, pipelined PCIe staging (`--stage-ring 1 --stage-next 1`), a `384 MiB` CUDA Graph reserve, and an expanded FP16 BasinKV hot slab (`--basinkv-resident 8192`) delivered both high throughput and strong reasoning reliability.
3. **Fixing hidden thermal bottlenecks:** Power-capping the RTX 3060 Ti to `130 W` and taming the Core i7-13700K to `PL1 125 W / PL2 135 W / 5.0 GHz` (ordered `Before=thermald.service`) eliminated sawtooth throttling on both chips and produced our fastest, most repeatable prefill and decode numbers.

These results are still **preliminary**—particularly until every quantization (`UD-IQ4_XS`, `UD-IQ2_XS`, and future variants) is re-benchmarked side-by-side under the exact same final thermal limits. Even so, the practical milestone is already clear: **running Qwen4-35B locally with performance and accuracy genuinely usable for day-to-day programming is already possible** (passing `15/15` execution-tested Python problems at nearly `100 tok/s` decode and `>1,070 tok/s` 63K prefill on an 8 GB card). Capable local AI is no longer just a toy demo—it is becoming a real, viable workflow—even though assembling the balanced hardware around the GPU (fast multi-core CPU, 64 GB RAM, PCIe 4.0 NVMe storage, and adequate cooling) still represents a significant upfront cost.

