# inkling2-sm86-lossless-tuning

**100% weight-lossless, zero-quality-degradation vLLM optimization toolkit for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on RTX 3090 / Ampere (SM86) workstations.**

> **Live Interactive Benchmark Report & Raw Audit Receipts:** [View the full optimization report (charts, hardware matrix, Pareto power curve, and raw TP4/TP2 benchmark HTML logs)](https://theinfamousjrod.github.io/inkling2-sm86-lossless-tuning/)

- **NVLink-Paired (`4× RTX 3090`, 2× NVLink4 pairs, `300 W` Eco-Turbo):** **327.9 tok/s sustained decode (`11.28 ms/step`, `3.05 ms` TPOT)**, **`10,903 tok/s` 16K prefill**, and **`1,008K` (1M token) context in `4m 5s`** with **zero W8/INT8 quantization**, **zero FP8 KV cache loss**, **full 1M / 262K context**, **`42/42` + `36/36` cold/warm recall**, **`14/14` goldens**, **`4/4` agentic checks**, **`79.91%` MMLU-1140**, **`99.0%` GSM8K**, and **`44/44` needle-in-a-haystack** recall (`<= 66 °C` peak).
- **Zero-NVLink Pure-PCIe (`NCCL_P2P_DISABLE=1`, `--disable-custom-all-reduce`, `VLLM_PCIE_COMM=1`, ZERO bridges / ZERO P2P):**
  - **`4× RTX 3090` (`TP4`, `1M` ctx, `300 W`):** **`290.5 tok/s` decode** (+25.3% over vanilla `231.9`), **`451.8 tok/s` 4-stream** (+27.5%), **`8,426 tok/s` 16K prefill** (**2.05×** vs. `4,116`), **`1M` context in `4m 31s`** (**2.04×** vs. `9m 12s`), **`+86.3%` warm 66K 2-stream**, **`1,392,141` KV tokens** (+27.6%), `42/42` recall + `14/14` goldens + `4/4` agentic PASS ([raw HTML report](https://theinfamousjrod.github.io/inkling2-sm86-lossless-tuning/tp4-non-nvlink-300w-bench-report.html)).
  - **`2× RTX 3090` (`TP2`, `262K` ctx, `280 W`):** **`216.7 tok/s` decode** (+17.3% over vanilla `184.8`), **`318.6 tok/s` 2-stream** (+23.7%), **`8,336 tok/s` 16K prefill** (**1.78×** vs. `4,686`), **`240K` prefill in `46.5 s`** (**1.68×** vs. `77.7 s`), **`+55.3%` warm 65K 2-stream**, **`381,748` KV tokens** (+38.2%), `36/36` recall + `14/14` goldens + `4/4` agentic PASS ([raw HTML report](https://theinfamousjrod.github.io/inkling2-sm86-lossless-tuning/tp2-non-nvlink-280w-bench-report.html)).
- Every optimization is **strictly env-var gated** and built reproducibly via `build_lossless_overlay.py` (using fail-fast `must_replace` assertions so upstream vLLM merges are immediately surfaced).

---

## Upstream Prerequisites, Credits & Tensor Core Unlock Disclosure

This toolkit builds directly on outstanding open-source community work: none of the upstream repos are vendored here so you always get their latest fixes and full credit goes to the original authors:

- **Base Ampere (SM86) vLLM Port:** [`Hiutaky/vllm` (`ampere-port` branch)](https://github.com/Hiutaky/vllm/tree/ampere-port) & upstream [`vllm-project/vllm#69165`](https://github.com/vllm-project/vllm/pull/69165) / [`#69444`](https://github.com/vllm-project/vllm/pull/69444): provides the foundational SM86 port of `Inkling-2-Mini`.
- **Lossless Triton Helper Kernels:** [`lulakien/inkling2-mini-3090-recipe`](https://github.com/lulakien/inkling2-mini-3090-recipe): source of the lossless `skinny_gemm.py`, `attention_sm90.py`, `attn_res.py`, `e4m3.py`, and `VLLM_SCONV_TAIL` / `INKLING2_FAR_ATTN` / `VLLM_ATTN_SPLITK` kernel foundations (we omit `lulakien`'s optional W8/INT8 dense weight quant and FP8 KV cache to remain 100% weight- & KV-lossless).
- **Optional Tensor Core Unlock (GeForce RTX 3090 Only):** [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) (GPL-2.0 pre-driver Linux kernel module): lifts NVIDIA's consumer GeForce FP32-accumulate BF16/FP16 Tensor Core rate cap (~71 TFLOPS &rarr; ~142 TFLOPS on GA102).
  - **When you need it:** Required on consumer GeForce RTX 3090s if you want to reproduce our exact **~10.9K tok/s 16K prefill / `4m 5s` 1M-context** numbers. **Not needed** on workstation/datacenter Ampere cards (RTX A6000 / A5000 / A40 / A100), which already ship unlocked in hardware.
  - **What happens *without* `gpu-unlock`:** Every single optimization in this repo and [`vllm-nvlink-pair-comm`](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm) still works out of the box! You still get the full NVLink/DMA collective speedup, `VLLM_MARKOV_FUSED=1` (`2.93×`), `VLLM_SCONV_TAIL=1` (+22 to 32% KV cache), `iommu=pt`, and Eco-Turbo V/F savings: simply re-run `tools/humming_autotune_sm86.py` (~4 min) to generate Humming configs tuned for stock 71-TFLOPS compute instead of using the pre-baked `*_unlocked.json` configs.
  - **Quick check to see if your RTX 3090 is unlocked (~142 vs. ~71 TFLOPS):**
    ```bash
    # Check kernel boot parameter + quick BF16 FP32-accum GEMM probe inside your vLLM container:
    grep -o 'gpu_unlock[^ ]*' /proc/cmdline || echo "gpu_unlock not active in /proc/cmdline"
    python3 -c 'import torch, time; a=torch.randn(4096,4096,dtype=torch.bfloat16,device="cuda"); b=torch.randn(4096,4096,dtype=torch.bfloat16,device="cuda"); [a@b for _ in range(10)]; torch.cuda.synchronize(); t=time.perf_counter(); [a@b for _ in range(50)]; torch.cuda.synchronize(); print(f"{50*2*4096**3/(time.perf_counter()-t)/1e12:.1f} TFLOPS (~71=stock, ~130-142=unlocked)")'
    ```
- **Speed + Quality Benchmark Suite (used for every MMLU, GSM8K, recall, and `ms/step` gate in this project):** [`TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests`](https://github.com/TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests)
- **Verification Harness:** [`thinking-machines-lab/inkling-verify`](https://github.com/thinking-machines-lab/inkling-verify): used for full 44-case needle-in-a-haystack validation.

---

## Hardware Applicability & Portability Matrix

Use this table to pick **exactly** the pieces that apply to your machine:

| Optimization / Tool | Exact Rig Only (WRX80 + `gpu-unlock`) | Any RTX 3090 / SM86 (No NVLink) | 2× 3090 / Ampere w/ NVLink (TP2) | 4× 3090 / Ampere w/ 2× NVLink Pairs (TP4) | Any GPU Running Inkling-2-Mini (4090/5090/H100) | Any vLLM Multi-GPU Linux Host |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`vllm-nvlink-pair-comm` (`TP4-HIERAR v3`)** | - | - | - | **YES (5.49× prefill, 4.0× dec)** | - | **Any model on 2×NVLink TP4** |
| **`vllm-nvlink-pair-comm` (`TP2-NVLink4 v1`)** | - | - | **YES (5.44× AR, 3.77× AG)** | - | - | **Any model on NVLink TP2** |
| **`vllm-nvlink-pair-comm` (`PCIe-CE v1`, `VLLM_PCIE_COMM=1`)** | - | **YES (2×/4× PCIe: 3.0 to 3.75× AR, 3.8 to 4.27× AG!)** | Fallback | Fallback | **YES (4090/5090 PCIe!)** | **Any non-NVLink TP2/TP4/TP8** |
| **`VLLM_MARKOV_FUSED=1`** (Fused DSpark Markov step, **2.93×**) | - | **YES** | **YES** | **YES** | **YES (any GPU w/ DSpark)** | - |
| **`VLLM_SCONV_TAIL=1`** (+33 to 59% KV cache, PR #69444) | - | **YES** | **YES** | **YES** | **YES** | - |
| **`INKLING2_FAR_ATTN=1`**, **`VLLM_ATTN_RES_2PASS=1`**, in-place softcap | - | **YES** | **YES** | **YES** | **YES** | - |
| **`VLLM_ATTN_SM86_TUNE=1`** (`BN=32, w=4, stg=3, SCALAR_PAGE`) | - | **YES (+3 to 5%)** | **YES** | **YES** | SM86/SM80 only | - |
| **`VLLM_SKINNY_GEMM=1`**, **`VLLM_ATTN_SPLITK=5`**, **`DECODE_SPLIT_MULT=2`** | - | **YES** | **YES** | **YES** | SM86 tuned | - |
| **`tools/humming_autotune_sm86.py`** (Exact-bracket deterministic Humming v3) | Pre-baked JSONs are for unlocked 3090 | **Re-run tool for YOUR cards (4 min!)** | **Re-run `--tp 2`** | **Re-run `--tp 4`** | Works for any Humming GPU | - |
| **DSpark schedule `[[1,1,7],[2,2,7],[3,4,5]]`** | - | Test | Keep uniform `k=7` | **YES (+11% c4)** | Test per TP | - |
| **`tools/ampere_vf_tune.sh`** (V/F curve shift + `-lgc` ceiling) | Exact offsets (`+75/+120`) are silicon-specific | **YES (tune per silicon)** | **YES** | **YES** | Ampere/Ada/Blackwell | - |
| **Host `cpu-performance.service` + GRUB `iommu=pt pcie_aspm=off`** | - | **YES** | **YES** | **YES (+2.6 to 7.3% DMA)** | **YES** | **YES (AMD/Intel Linux)** |
| **[`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) initramfs (142 TFLOPS BF16 FP32-accum)** | Optional upstream prerequisite | Optional on 3090 | Optional on 3090 | Optional on 3090 | N/A on A6000/A5000/H100 | - |

---

## Included Tools & Structure

- `build_lossless_overlay.py`: Reproducible CLI patcher that clones your base `Hiutaky/vllm` Ampere overlay and applies all 100%-lossless optimizations (`VLLM_MARKOV_FUSED`, `VLLM_ATTN_SM86_TUNE`, `VLLM_SCONV_TAIL`, `VLLM_SKINNY_GEMM`, `VLLM_ATTN_RES_2PASS`, `VLLM_ATTN_SPLITK`, `VLLM_DECODE_SPLIT_MULT`, Humming SM86 tune hook, in-place softcap, and `vllm-nvlink-pair-comm`).
- `tools/humming_autotune_sm86.py`: Exact-bracket, strictly deterministic (`use_stream_k=False`) Humming NVFP4/MXFP8 MoE GEMM autotuner. Run `--tp 2` or `--tp 4` on **your own GPU** (stock or `gpu-unlock`, 3090 or A6000) to generate optimal kernel configs in ~4 minutes without introducing bf16-atomic MMLU jitter.
- `configs/humming_v3_tp{2,4}_sm86_unlocked.json`: Ready-to-use configs tuned on unlocked RTX 3090 (142 TFLOPS). *(If running stock 71-TFLOPS GeForce 3090s, re-run `tools/humming_autotune_sm86.py`!)*
- `tools/ampere_vf_tune.sh`: Bounded, memory-clock-safe NVML V/F curve + boost ceiling + power-limit helper.
- `tools/host-tuning/`: `cpu-performance.service`, `99-pcie-iommu-passthrough.cfg`, and `30-vf-undervolt.conf.example`.
- `examples/`: Parameterized TP4 (1M context) and TP2 (262K context) Docker launch templates.

---

## Quickstart

### 1. Build the Isolated Lossless vLLM Overlay
Prerequisites:
- Base `Hiutaky/vllm` Ampere overlay (e.g. `~/.local/share/inkling-vllm-overlay`)
- `lulakien` lossless Triton helper files (`skinny_gemm.py`, `e4m3.py`, `attention_sm90.py`, `attn_res.py`, `moe_align_block_size.py`)
- Optional (multi-GPU TP2/TP4/TP8 rigs, both NVLink-paired AND non-NVLink PCIe): sibling repo `../vllm-nvlink-pair-comm` (omit `--comm-dir` on single-GPU rigs; on non-NVLink multi-GPU rigs pass `--comm-dir` and enable `VLLM_PCIE_COMM=1`)

```bash
python3 build_lossless_overlay.py \
  --orig ~/.local/share/vllm-inkling-base \
  --out ~/.local/share/vllm-inkling2-lossless-opt \
  --lulakien-patches /path/to/lulakien-patches \
  --humming-dir ./configs
  # Add --comm-dir ../vllm-nvlink-pair-comm/vllm_nvlink_pair_comm on multi-GPU TP2/TP4 rigs (NVLink OR pure-PCIe via VLLM_PCIE_COMM=1)
```

### 2. (Recommended for Non-Unlocked or Different GPUs) Autotune Humming v3 for Your Silicon
```bash
# Inside your vLLM container on 1 GPU:
python3 tools/humming_autotune_sm86.py --tp 4 --out configs/humming_v3_tp4_custom.json
python3 tools/humming_autotune_sm86.py --tp 2 --out configs/humming_v3_tp2_custom.json
```

### 3. Apply Host Tuning (Optional, System-Wide Boost)
```bash
# CPU performance governor (AMD amd-pstate-epp / Intel)
sudo cp tools/host-tuning/cpu-performance.service /etc/systemd/system/
sudo systemctl enable --now cpu-performance.service

# PCIe IOMMU passthrough (eliminates AMD-Vi / VT-d IOTLB latency on DMA)
sudo cp tools/host-tuning/99-pcie-iommu-passthrough.cfg /etc/default/grub.d/
sudo update-grub   # takes effect on next reboot
```

### 4. Tune Your RTX 3090 V/F Curve (Start Conservative!)
```bash
sudo install -m 0755 tools/ampere_vf_tune.sh /usr/local/bin/ampere_vf_tune.sh
# Example starting point: +75 MHz V/F shift, 1935 MHz ceiling, 300 W cap on GPU 0
sudo /usr/local/bin/ampere_vf_tune.sh 0 75 1935 300
# Always validate with MMLU / GSM8K / long-context recall before increasing offset!
```

### 5. Launch
Edit and run `examples/launch-tp4-3090-nvlink-pairs.sh` (TP4, 1M ctx) or `examples/launch-tp2-3090-nvlink.sh` (TP2, 262K ctx).

---

## Verified LocalMaxxing Results, Optional DFlash2 Add-On & Apache 2.0 Variants

### Full LocalMaxxing Verified Suite (Stock `thinkingmachines/Inkling-2-Mini` NVFP4, 330 W, < 76 C Guard)
- **Verified Speed Tests (`temp=0`, `verifiedRun: true`, `APPROVED`):**
  - **4x RTX 3090 (TP4, 1M ctx):** Built-in DSpark **327.9 tok/s** (`reasoning-v1`, `cmx13k7dp02tdnw01l44yoi88`) and **353.4 tok/s** (`code-v1`, `cmx13klw902tgnw01om2lpkek`).
  - **2x RTX 3090 (TP2, 262K ctx):** Built-in DSpark **222.6 tok/s** (`reasoning-v1`, `cmx13l8s802tlnw01v5kmc9yk`) and **228.7 tok/s** (`code-v1`, `cmx13lq7t02tonw01b1628bdu`).
- **KV-Cache Sweeps & Inference Matrices (`APPROVED`):** 4x 3090 16K to 900K (237.9 to 117.9 tok/s, 18-cell matrix `cmx14dcjp002srr0179zs2yik`: 10,625 tok/s 16K prefill, 458.5 tok/s c4 decode); 2x 3090 16K to 200K (175.2 to 121.8 tok/s, 12-cell matrix `cmx14m081000flu01e6691e2f`).
- **Quality & Agentic Evals on 4x RTX 3090 (`APPROVED`):** HumanEval+ **90.24%** (148/164), MBPP+ **81.97%** (355/378), ARC-Challenge **96.46%** (654/678), GSM8K **96.05%** (292/304), HellaSwag **75.74%** (843/1,113), CRUD-Bench **95.00%** (38/40 across 100% coverage), Terminal-Bench 2.1 **23.53%** (4/17 across 2 capped shards).

### Optional External Drafter Companion Repo: [`TheInfamousJrod/inkling2-dflash2-vllm`](https://github.com/TheInfamousJrod/inkling2-dflash2-vllm)
Because [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (Apache 2.0) requires downloading a separate **0.99 GB BF16** draft checkpoint and relies on 4 universal upstream vLLM bugfixes plus optional env-var-gated Turbo v1 (`VLLM_GREEDY_LOCAL_ARGMAX`, `E044` drafter-only `lm_head`, `E042` 3D Triton SWA, `E046` fast text embeds, `VLLM_FUSED_TOPK_AG`) and Wave 2 Turbo v2 patches (`VLLM_INKLING_W8=attn,wo_ud,draft`, SM86 Humming FP8 `draft_lm_head`, `vllm#70473` same-step short-conv fix, THP UVA `candidate_selector` offload), it lives in its own companion repository and composes cleanly on top of this overlay:
- **4x RTX 3090 + DFlash2 (`Turbo v2`, `1M` BF16 KV + Vision):** **`10.01-10.20 ms/step`**, **`306.3 / 474.5 / 520.1 tok/s`** `SPEED-Bench 1k c1/c2/c4` (`+35.9%` `c=1` vs Turbo v1), **`237.0 tok/s`** at `1,008K` decode with **`0.717s` warm 1M TTFT (`5.1x` faster)**, **`1,530,993`** lossless BF16 KV tokens (`1.46x @ 1M`), **`80.00%` MMLU-1140**, **`97.5%` GSM8K-200**, **`91.46%` HumanEval+**, **`100%` CRUD-Bench (`8/8`)**, and **`84/84` (100%)** 1M recall (`74 C` peak). Prior verified LocalMaxxing 4x Turbo v1 records stand at **`442.4 tok/s`** `reasoning-v1` (`cmx3lbcib08xiny011qalsec8`) and **`422.3 tok/s`** `code-v1` (`cmx3lbd1y08xlny01qbx4qlyn`).
- **2x RTX 3090 + DFlash2 (`Turbo v2`, doubled `262K -> 512K` lossless BF16 KV + Vision):** Unlocks full **`524,288` context (`559,929` pinned KV tokens, 0 OOMs; `654,892` w/ `embed_tokens` offload)** with **`363.1 tok/s` `APPROVED` `code-v1`** (`cmxbaeofu001pnx01zvrkxfxj`), **5/5 `APPROVED` KV-cache sweep (`16K` to `458K`)**, **14-cell `APPROVED` Matrix (`0..256K`)**, **`514.2 tok/s`** `SPEED-Bench 1k c4`, **`78/78` (100%)** 496K recall, **`79.47%` MMLU-1140**, **`97.5%` GSM8K-200**, and **`89.63%` HumanEval+** (`65 C` max).
- **Tested Apache 2.0 Anti-Overthinking Fine-Tunes (paired on 4x and 2x 3090 + DFlash2, local-only):** On Wave 2 Turbo v2 (4x 1M), merged [`nokeepai/Inkling-2-Mini-Prime`](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime) v1.1 (`ea1732e3`) delivers full Turbo v2 speed with zero LoRA penalty (`10.06-10.19 ms/step`, `469.3 tok/s` code), **`99.0%` GSM8K** (`-46.2%` tokens, `1.88x` faster), **`100%` CRUD-Bench (`8/8`)** in `39.3s` (`-54.8%` tokens), **`91.85%` mean HumanEval+** (`2x` faster), and `79.91%` MMLU (`911/1140`). See [`inkling2-dflash2-vllm`](https://github.com/TheInfamousJrod/inkling2-dflash2-vllm) for the full Wave 1 + Wave 2 variant matrices including `nokeepai/Inkling-2-Mini-Unbound`, `autotrust/inkling-2-mini-concise`, `harness-hub/Inkling-2-Mini-hermes-adapted`, and `harness-hub/Inkling-2-Mini-pi-adapted-preview`.

---

## Maintenance Notes
- **When upgrading vLLM:** Re-run `build_lossless_overlay.py` against the new base overlay. Every patch uses exact fail-fast assertions (`must_replace`), immediately flagging anything upstream vLLM has merged or refactored.
- **When switching to another model (Llama / Qwen / DeepSeek):** Keep `vllm-nvlink-pair-comm` (`VLLM_TP4_HIERAR=1` / `VLLM_TP2_NVLINK=1`), host tuning (`cpu-performance`, `iommu=pt`), and `ampere_vf_tune.sh`; drop the `Inkling-2`-specific env vars (`VLLM_SCONV_TAIL`, `VLLM_MARKOV_FUSED`, `INKLING2_FAR_ATTN`, `VLLM_HUMMING_SM86_TUNE`, etc.).

## Companion Repositories & Mirrors
- **Interactive Hardware x Model Benchmark Hub:** [GitHub Repo](https://github.com/TheInfamousJrod/local-llm-hardware-benchmarks) | [Live GitHub Pages](https://theinfamousjrod.github.io/local-llm-hardware-benchmarks/) | [Live HF Space](https://huggingface.co/spaces/ronburgundyswanson/local-llm-hardware-benchmarks) | [HF Benchmark Dataset](https://huggingface.co/datasets/ronburgundyswanson/local-llm-hardware-benchmarks-data)
- **Hugging Face Mirror & Collection:** [`ronburgundyswanson/inkling2-sm86-sm120-lossless-tuning`](https://huggingface.co/datasets/ronburgundyswanson/inkling2-sm86-sm120-lossless-tuning) | [Full Toolkit Collection](https://huggingface.co/collections/ronburgundyswanson/local-llm-hardware-benchmarks-and-vllm-tuning-toolkits-6b1474aa4df96aab3c8ed7f6)
- **Qwen4-35B-A3B SM86 & SM120 tuning:** [`TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning`](https://github.com/TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning)
- **Inkling-2-Mini SM120 (RTX 5090) lossless tuning:** [`TheInfamousJrod/inkling2-sm120-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm120-lossless-tuning)

## License
Apache 2.0.
