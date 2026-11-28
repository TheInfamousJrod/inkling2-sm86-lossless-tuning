#!/usr/bin/env python3
"""Build a clean, strictly weight-lossless, env-var-toggleable vLLM overlay copy at
<out> from the untouched original
<orig>.

NO W8 / INT8 weight quantization is included. Every optimization is toggleable via env vars:
  VLLM_SCONV_TAIL=1             short-conv tail KV manager (PR #69444)
  VLLM_SKINNY_GEMM=1            split-K BF16 skinny GEMM for loop controllers & dynamic sconv
  VLLM_ATTN_RES_2PASS=1         bit-identical 2-pass prefill attn_res
  VLLM_ATTN_SPLITK=N            split-KV full-attention prefill (0/1=off, e.g. 5)
  INKLING2_FAR_ATTN=1           far-block relative-attention fast path
  VLLM_DECODE_SPLIT_MULT=N      SM86 decode split-KV multiplier (1=stock, e.g. 2/3/4)
  VLLM_HUMMING_STREAM_K=1       enable Humming Stream-K on MoE GEMMs
  VLLM_HUMMING_SM86_TUNE=path   load empirically tuned SM86 Humming JSON configs
  VLLM_TP4_HIERAR=1             TP4 Hierarchical NVLink4-P2P + Dual-Link Mapped Host AR/AG
  VLLM_ALIGN_MODE=cuda|auto     MoE align backend (cuda=stock _moe_C, auto=lulakien Triton)
  VLLM_KV_MARGIN_FLOOR_MB=N     optional extensible KV margin floor
"""
import argparse, os, py_compile, shutil
from pathlib import Path

_ap = argparse.ArgumentParser(description="Build an isolated, 100% weight-lossless, env-gated vLLM overlay for Inkling-2-Mini on SM86.")
_ap.add_argument("--orig", required=True, type=Path, help="Path to untouched base vLLM/Inkling2 overlay")
_ap.add_argument("--out", required=True, type=Path, help="Destination path for optimized isolated overlay")
_ap.add_argument("--comm-dir", type=Path, default=None, help="Optional directory containing tp4_hierar.py and tp2_nvlink.py from vllm-nvlink-pair-comm (auto-detected if cloned as a sibling repo; omit for single-GPU or non-NVLink PCIe setups)")
_ap.add_argument("--lulakien-patches", required=True, type=Path, help="Directory containing lossless Triton helpers (skinny_gemm.py, e4m3.py, attention_sm90.py, attn_res.py, moe_align_block_size.py)")
_ap.add_argument("--humming-dir", type=Path, default=Path(__file__).resolve().parent / "configs", help="Directory containing humming_v3_tp2*.json and humming_v3_tp4*.json")
_args = _ap.parse_args()

ORIG = _args.orig.expanduser().resolve()
OPT = _args.out.expanduser().resolve()
LK = _args.lulakien_patches.expanduser().resolve()
HUMMING_DIR = _args.humming_dir.expanduser().resolve()

_default_comm = (Path(__file__).resolve().parent.parent / "vllm-nvlink-pair-comm" / "vllm_nvlink_pair_comm").resolve()
if _args.comm_dir is not None:
    COMM_DIR = _args.comm_dir.expanduser().resolve()
    if not (COMM_DIR / "tp4_hierar.py").exists() or not (COMM_DIR / "tp2_nvlink.py").exists():
        raise FileNotFoundError(f"--comm-dir {COMM_DIR} does not contain tp4_hierar.py and tp2_nvlink.py")
    HAS_COMM = True
elif (_default_comm / "tp4_hierar.py").exists() and (_default_comm / "tp2_nvlink.py").exists():
    COMM_DIR = _default_comm
    HAS_COMM = True
else:
    COMM_DIR = None
    HAS_COMM = False

# Start from a completely fresh copy of the untouched original overlay
if OPT.exists():
    shutil.rmtree(OPT)
shutil.copytree(ORIG, OPT)
print("Fresh copy created at", OPT)


def must_replace(path: Path, old: str, new: str, label: str):
    txt = path.read_text()
    if old not in txt:
        raise RuntimeError(f"Pattern not found in {path} for {label}:\n{old[:200]}")
    assert txt.count(old) == 1, f"Pattern matched {txt.count(old)} times in {path} for {label}"
    path.write_text(txt.replace(old, new, 1))
    print(f"  patched [{label}] -> {path.relative_to(OPT)}")


# 1. Copy standalone lossless helper modules: skinny_gemm.py, e4m3.py, tp4_hierar.py
shutil.copy2(LK / "skinny_gemm.py", OPT / "models/inkling2/nvidia/ops/skinny_gemm.py")
sg_p = OPT / "models/inkling2/nvidia/ops/skinny_gemm.py"
sg_txt = sg_p.read_text()
if "launch_pdl=True" in sg_txt:
    sg_txt = "from . import pdl_supported\n" + sg_txt.replace("launch_pdl=True", "launch_pdl=pdl_supported()")
    sg_p.write_text(sg_txt)
shutil.copy2(LK / "e4m3.py", OPT / "models/inkling2/nvidia/ops/e4m3.py")
if HAS_COMM:
    shutil.copy2(COMM_DIR / "tp4_hierar.py", OPT / "distributed/device_communicators/tp4_hierar.py")
    shutil.copy2(COMM_DIR / "tp2_nvlink.py", OPT / "distributed/device_communicators/tp2_nvlink.py")
    HAS_PCIE_COMM = (COMM_DIR / "pcie_comm.py").exists()
    if HAS_PCIE_COMM:
        shutil.copy2(COMM_DIR / "pcie_comm.py", OPT / "distributed/device_communicators/pcie_comm.py")
        print("  copied skinny_gemm.py (pdl safe), e4m3.py, tp4_hierar.py (v3), tp2_nvlink.py (v1), pcie_comm.py (v1)")
    else:
        print("  copied skinny_gemm.py (pdl safe), e4m3.py, tp4_hierar.py (v3), tp2_nvlink.py (v1)")
else:
    HAS_PCIE_COMM = False
    print("  copied skinny_gemm.py (pdl safe), e4m3.py (skipped custom collectives: --comm-dir not provided/found)")

# 2. VLLM_SCONV_TAIL=1 (sconv_swa_attn.py, inkling2/nvidia/ops/sconv.py, inkling/nvidia/ops/sconv.py)
p = OPT / "models/inkling/nvidia/sconv_swa_attn.py"
must_replace(
    p,
    "from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager",
    "import os as _os\nfrom dataclasses import dataclass as _dataclass\n"
    "from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, SlidingWindowManager",
    "sconv_swa_attn imports",
)
must_replace(
    p,
    "_K, _V, _ATTN, _MLP = 0, 1, 2, 3\n",
    """_K, _V, _ATTN, _MLP = 0, 1, 2, 3

_SCONV_TAIL = _os.environ.get("VLLM_SCONV_TAIL", "0") == "1"


class SconvStateManager(DFlashSlidingWindowManager):
    @_dataclass(frozen=True, slots=True)
    class Params(DFlashSlidingWindowManager.Params):
        hit_alignment_tokens: int = 0

        @property
        def tail_tokens(self) -> int:
            return (
                self.sliding_window
                + self.num_speculative_tokens * self.max_in_flight_steps
                + self.hit_alignment_tokens
            )

    find_longest_cache_hit = SlidingWindowManager.__dict__["find_longest_cache_hit"]
    reachable_block_mask = SlidingWindowManager.__dict__["reachable_block_mask"]

    def __init__(self, kv_cache_group, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        params = self.manager_config.params
        assert isinstance(params, SconvStateManager.Params)
        assert self.cache_hit_alignment_tokens <= params.hit_alignment_tokens, (
            "conv-state tails shorter than the prefix-hit alignment"
        )
""",
    "sconv_swa_attn manager",
)
must_replace(
    p,
    """        return SlidingWindowManager.layer_config(
            spec, sliding_window=self.sliding_window
        )""",
    """        if _SCONV_TAIL:
            return SconvStateManager.layer_config(
                spec,
                sliding_window=self.sliding_window,
                num_speculative_tokens=vllm_config.num_speculative_tokens,
                max_in_flight_steps=vllm_config.max_concurrent_batches,
                num_lookahead_tokens=vllm_config.num_lookahead_tokens,
                hit_alignment_tokens=vllm_config.cache_config.block_size
                * (2 if str(vllm_config.cache_config.cache_dtype).startswith("fp8") else 1),
            )
        return SlidingWindowManager.layer_config(
            spec, sliding_window=self.sliding_window
        )""",
    "sconv_swa_attn layer_config",
)

must_replace(
    OPT / "models/inkling2/nvidia/ops/sconv.py",
    "    tl.store(dst, cur, mask=tc_mask & valid[:, None])",
    "    tl.store(dst, cur, mask=tc_mask & (slot >= N)[:, None])",
    "inkling2 sconv null-block mask",
)
must_replace(
    OPT / "models/inkling/nvidia/ops/sconv.py",
    "        tl.where(actual, query_start, 0),",
    "        tl.where(actual, query_start, num_actual_tokens),",
    "inkling sconv padding query_start",
)

# 3. VLLM_SKINNY_GEMM=1 (+ optional VLLM_SKINNY_GEMM_B1=1, VLLM_SKINNY_GEMM_GF=1) (loop.py + sconv.py)
p = OPT / "models/inkling2/nvidia/loop.py"
must_replace(
    p,
    "class Inkling2LoopDecoderLayer(Inkling2DecoderLayer):",
    """import os as _os_skinny
_USE_SKINNY_ENV = _os_skinny.environ.get("VLLM_SKINNY_GEMM", "0") == "1"
_USE_SKINNY_B1 = _os_skinny.environ.get("VLLM_SKINNY_GEMM_B1", "0") == "1"
_USE_SKINNY_GF = _os_skinny.environ.get("VLLM_SKINNY_GEMM_GF", "0") == "1"


def _use_skinny(x: torch.Tensor, w: torch.Tensor) -> bool:
    if not _USE_SKINNY_ENV:
        return False
    from .ops.skinny_gemm import eligible
    min_b = 1 if _USE_SKINNY_B1 else 2
    return (
        x.dim() == 3
        and x.shape[0] >= min_b
        and 2 <= x.shape[1]
        and torch.cuda.get_device_capability(x.device)[0] < 9
        and x.shape[0] == w.shape[0]
        and eligible(x, w)
    )


class Inkling2LoopDecoderLayer(Inkling2DecoderLayer):""",
    "loop.py skinny helper",
)
must_replace(
    p,
    """        hidden = torch.bmm(pair, self.controller_down[streams].transpose(1, 2))
        gain_forget = torch.bmm(
            hidden,
            self.controller_gain_forget[streams].transpose(1, 2),
            out_dtype=torch.float32,
        )""",
    """        down = self.controller_down[streams]
        if _use_skinny(pair, down):
            from .ops.skinny_gemm import skinny_gemm
            hidden = skinny_gemm(pair, down)
        else:
            hidden = torch.bmm(pair, down.transpose(1, 2))
        gf_w = self.controller_gain_forget[streams]
        if _USE_SKINNY_GF and _use_skinny(hidden, gf_w):
            from .ops.skinny_gemm import skinny_gemm
            gain_forget = skinny_gemm(hidden, gf_w, out_dtype=torch.float32)
        else:
            gain_forget = torch.bmm(
                hidden,
                gf_w.transpose(1, 2),
                out_dtype=torch.float32,
            )""",
    "loop.py skinny dispatch",
)

p = OPT / "models/inkling2/nvidia/sconv.py"
must_replace(
    p,
    "        return nn.functional.linear(x, self.weight_proj)",
    """        import os as _os_sc
        if (
            _os_sc.environ.get("VLLM_SKINNY_GEMM", "0") == "1"
            and 2 <= x.shape[0] <= 16
            and x.dim() == 2
            and torch.cuda.get_device_capability(x.device)[0] < 9
        ):
            from .ops.skinny_gemm import eligible, skinny_gemm
            if eligible(x, self.weight_proj):
                return skinny_gemm(x, self.weight_proj)
        return nn.functional.linear(x, self.weight_proj)""",
    "sconv.py skinny dispatch",
)

# 4. VLLM_ATTN_RES_2PASS=1 (attn_res.py) - pull clean 2pass kernel from lulakien's attn_res.py
lk_ar = (LK / "attn_res.py").read_text()
m_start = lk_ar.index("@triton.jit\ndef _attn_res_2pass_kernel(")
m_end = lk_ar.index("@triton.jit\ndef _attn_res_row_kernel(")
two_pass_block = lk_ar[m_start:m_end]
p = OPT / "models/inkling2/nvidia/ops/attn_res.py"
must_replace(
    p,
    "@triton.jit\ndef _attn_res_row_kernel(",
    "import os as _os_ar\n\n" + two_pass_block + "@triton.jit\ndef _attn_res_row_kernel(",
    "attn_res 2pass kernel",
)
must_replace(
    p,
    """    else:
        _attn_res_kernel[grid](*args, **meta, BLOCK_D=1024, num_warps=4)""",
    """    elif d == 2304 and _os_ar.environ.get("VLLM_ATTN_RES_2PASS", "0") == "1":
        _attn_res_2pass_kernel[grid](*args, **meta, BLOCK_D=1024, num_warps=4)
    else:
        _attn_res_kernel[grid](*args, **meta, BLOCK_D=1024, num_warps=4)""",
    "attn_res 2pass dispatch",
)

# 5. INKLING2_FAR_ATTN=1 & VLLM_ATTN_SM86_TUNE=1 (attention_sm90.py)
shutil.copy2(LK / "attention_sm90.py", OPT / "models/inkling2/nvidia/ops/attention_sm90.py")
asm90 = OPT / "models/inkling2/nvidia/ops/attention_sm90.py"
asm90_txt = asm90.read_text()
if "launch_pdl=True" in asm90_txt:
    asm90_txt = "from . import pdl_supported\n" + asm90_txt.replace("launch_pdl=True", "launch_pdl=pdl_supported()")
    asm90.write_text(asm90_txt)
# Add unlocked-SM86 scalar-page + BN=32, w=4, stg=3 fast path for full-attention bf16 prefill (env-gated!)
must_replace(
    asm90,
    '_FAR = os.environ.get("INKLING2_FAR_ATTN", "0") == "1"',
    '_FAR = os.environ.get("INKLING2_FAR_ATTN", "0") == "1"\n_SM86_ATTN_TUNE = os.environ.get("VLLM_ATTN_SM86_TUNE", "0") == "1"',
    "attention_sm90 sm86 env",
)
must_replace(
    asm90,
    "    FAR: tl.constexpr = False,\n):",
    "    FAR: tl.constexpr = False,\n    SCALAR_PAGE: tl.constexpr = False,\n):",
    "attention_sm90 scalar_page arg",
)
must_replace(
    asm90,
    """        for i in range(num_far):
            n = n_lo + split + i * num_splits
            keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
            page = tl.load(block_table + keys // PAGE)
            kv_ptrs = page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off""",
    """        for i in range(num_far):
            n = n_lo + split + i * num_splits
            keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
            if SCALAR_PAGE:
                key0 = n * BLOCK_N
                page = tl.load(block_table + key0 // PAGE).to(tl.int64)
                kv_ptrs = page * stride_kv_blk + ((key0 % PAGE) + tl.arange(0, BLOCK_N)) * stride_kv_slot + kv_off
            else:
                page = tl.load(block_table + keys // PAGE)
                kv_ptrs = page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off""",
    "attention_sm90 scalar_page far loop",
)
must_replace(
    asm90,
    """    _rel_attention_kernel[grid](
        q,
        key_cache,
        value_cache,
        rel,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        out,
        lse,
        gate,
        sinks,
        softmax_scale,
        num_tokens,
        num_splits,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        rel.stride(0),
        block_table.stride(0),
        *out_strides,
        gate.stride(0),
        sinks.stride(0),
        H=num_heads,
        G=group,
        D=head_dim,
        E=extent,
        PAGE=page,
        WINDOW=window,
        DRAFT=draft,
        MODE=mode,
        BLOCK_M=block_m,
        BLOCK_N=64 if block_m >= 128 else 128 if block_m <= 32 else 64,
        num_warps=8 if block_m >= 128 else 4,
        num_stages=2,
        FAR=_FAR,
    )""",
    """    use_sm86_fast = (
        _SM86_ATTN_TUNE
        and window == 0
        and not draft
        and block_m >= 128
        and max_query_len >= 512
        and page >= 32
        and page % 32 == 0
        and key_cache.element_size() >= 2
    )
    _bn = 32 if use_sm86_fast else (64 if block_m >= 128 else 128 if block_m <= 32 else 64)
    _nw = 4 if use_sm86_fast else (8 if block_m >= 128 else 4)
    _ns = 3 if use_sm86_fast else 2
    _rel_attention_kernel[grid](
        q,
        key_cache,
        value_cache,
        rel,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        out,
        lse,
        gate,
        sinks,
        softmax_scale,
        num_tokens,
        num_splits,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        rel.stride(0),
        block_table.stride(0),
        *out_strides,
        gate.stride(0),
        sinks.stride(0),
        H=num_heads,
        G=group,
        D=head_dim,
        E=extent,
        PAGE=page,
        WINDOW=window,
        DRAFT=draft,
        MODE=mode,
        BLOCK_M=block_m,
        BLOCK_N=_bn,
        num_warps=_nw,
        num_stages=_ns,
        FAR=_FAR,
        SCALAR_PAGE=use_sm86_fast,
    )""",
    "attention_sm90 sm86 dispatch",
)
# Also preserve Humming v3 tuned JSONs inside OPT overlay if present in WORK
for _dst, _pats in [("humming_v3_tp2.json", ["humming_v3_tp2.json", "humming_v3_tp2_sm86_unlocked.json"]), ("humming_v3_tp4.json", ["humming_v3_tp4.json", "humming_v3_tp4_sm86_unlocked.json"])]:
    for _p in _pats:
        if (HUMMING_DIR / _p).exists():
            shutil.copy2(HUMMING_DIR / _p, OPT / "models/inkling2/nvidia/ops" / _dst)
            print(f"  copied {_p} -> {_dst} into overlay")
            break
print("  installed attention_sm90.py (INKLING2_FAR_ATTN + VLLM_ATTN_SM86_TUNE env-gated)")

# 6. VLLM_ATTN_SPLITK (models/inkling2/nvidia/attention.py) - exact lulakien lossless split-KV prefill (NO w8!)
p = OPT / "models/inkling2/nvidia/attention.py"
must_replace(
    p,
    "from .ops.attention_sm90 import MODE_OUT_LSE, rel_attention",
    """import os as _os_sk
from vllm.triton_utils import triton as _triton_sk
from .ops import pdl_supported as _pdl_supported_sk
from .ops.attention import _rel_decode_combine_kernel
from .ops.attention_sm90 import MODE_OUT_LSE, MODE_PARTIAL, rel_attention

_SPLITK = max(0, min(int(_os_sk.environ.get("VLLM_ATTN_SPLITK", "0") or "0"), 8))


def _plan_splitk_prefill(is_local: bool, nt: int, seq_lens) -> int:
    if _SPLITK <= 1 or is_local or nt < 1024 or use_sm100_kernels():
        return 0
    if seq_lens is None or seq_lens.size == 0 or int(seq_lens.max()) < 32768:
        return 0
    try:
        if torch.cuda.is_current_stream_capturing():
            return 0
    except Exception:
        return 0
    blocks = int(seq_lens.min()) // 64
    return min(_SPLITK, blocks) if blocks >= 2 else 0""",
    "attention.py splitk helper",
)
must_replace(
    p,
    """        if num_decode_tokens < num_tokens:
            out = q.new_empty(
                (num_tokens - num_decode_tokens, self.num_heads, self.head_dim),
                dtype=torch.float32,
            )
            lse = q.new_empty((self.num_heads, out.shape[0]), dtype=torch.float32)
            if md is not None:
                num_splits, use_scheduler = plan_attention(
                    self.is_local,
                    md.query_lens_cpu[num_decodes:],
                    md.seq_lens_cpu[num_decodes:],
                    self.num_heads,
                    self.num_kv_heads,
                )
                self._fa4_attention(
                    md,
                    kv_cache,
                    clipped_q[num_decode_tokens:],
                    rel_logits[num_decode_tokens:],
                    out,
                    lse,
                    num_splits,
                    use_scheduler,
                    num_decodes,
                )
            else:
                out.zero_()
                lse.zero_()
            gate_sink(
                out,
                gate[num_decode_tokens:],
                lse.t(),
                sinks[num_decode_tokens:],
                output[num_decode_tokens:],
            )""",
    """        if num_decode_tokens < num_tokens:
            split_done = False
            if md is not None:
                num_dec_tok = md.num_decode_tokens if num_decodes else 0
                nt_pre = md.num_actual_tokens - num_dec_tok
                splitk = _plan_splitk_prefill(self.is_local, nt_pre, md.seq_lens_cpu[num_decodes:])
                if splitk > 1 and nt_pre > 0:
                    cu_q = md.query_start_loc[num_decodes:]
                    if num_decodes:
                        cu_q = cu_q - num_dec_tok
                    kc, vc = self._split_kv_cache(kv_cache)
                    try:
                        opart = q.new_empty((splitk, nt_pre, self.num_heads, self.head_dim), dtype=torch.float32)
                        lpart = q.new_empty((splitk, nt_pre, self.num_heads), dtype=torch.float32)
                    except torch.cuda.OutOfMemoryError:
                        opart = None
                        lpart = None
                    if opart is not None:
                        rel_attention(
                            clipped_q[num_decode_tokens : num_decode_tokens + nt_pre],
                            kc, vc, opart, lpart, rel_logits[num_decode_tokens:],
                            block_table=md.block_table[num_decodes:],
                            cache_seqlens=md.seq_lens[num_decodes:],
                            cu_seqlens_q=cu_q,
                            max_query_len=md.max_query_len,
                            softmax_scale=self.scaling,
                            window=0,
                            num_splits=splitk,
                            mode=MODE_PARTIAL,
                        )
                        _rel_decode_combine_kernel[(nt_pre, self.num_heads, 1)](
                            opart, lpart,
                            gate[num_decode_tokens:],
                            sinks[num_decode_tokens:],
                            output[num_decode_tokens:],
                            nt_pre,
                            nt_pre,
                            gate.stride(0),
                            sinks.stride(0),
                            H=self.num_heads,
                            D=self.head_dim,
                            NUM_SPLITS=splitk,
                            BLOCK_S=_triton_sk.next_power_of_2(splitk),
                            BLOCK_D=self.head_dim,
                            GATED=True,
                            num_warps=1,
                            launch_pdl=_pdl_supported_sk(),
                        )
                        split_done = True
            if not split_done:
                out = q.new_empty((num_tokens - num_decode_tokens, self.num_heads, self.head_dim), dtype=torch.float32)
                lse = q.new_empty((self.num_heads, out.shape[0]), dtype=torch.float32)
                if md is not None:
                    num_splits, use_scheduler = plan_attention(
                        self.is_local,
                        md.query_lens_cpu[num_decodes:],
                        md.seq_lens_cpu[num_decodes:],
                        self.num_heads,
                        self.num_kv_heads,
                    )
                    self._fa4_attention(
                        md, kv_cache,
                        clipped_q[num_decode_tokens:], rel_logits[num_decode_tokens:],
                        out, lse, num_splits, use_scheduler, num_decodes,
                    )
                else:
                    out.zero_()
                    lse.zero_()
                gate_sink(
                    out,
                    gate[num_decode_tokens:],
                    lse.t(),
                    sinks[num_decode_tokens:],
                    output[num_decode_tokens:],
                )""",
    "attention.py splitk prefill dispatch",
)

# 7. VLLM_DECODE_SPLIT_MULT (models/inkling2/nvidia/ops/attention.py)
must_replace(
    OPT / "models/inkling2/nvidia/ops/attention.py",
    "    return max(num_sms // work, min(num_sms // 8, 6 * num_sms // work))",
    """    import os as _os_dm
    _dm = int(_os_dm.environ.get("VLLM_DECODE_SPLIT_MULT", "1") or "1")
    base_splits = max(num_sms // work, min(num_sms // 8, 6 * num_sms // work))
    if _dm > 1:
        return min(128, base_splits * _dm)
    return base_splits""",
    "ops/attention.py decode split mult",
)

# 8. VLLM_HUMMING_STREAM_K & VLLM_HUMMING_SM86_TUNE (models/inkling2/nvidia/ops/moe_sm90.py)
must_replace(
    OPT / "models/inkling2/nvidia/ops/moe_sm90.py",
    """            # Stream-K adds the K slices into the output with bf16 atomics,
            # whose order (and so the result) changes from run to run.
            for _, _, kernel_config in tuning:
                kernel_config["use_stream_k"] = False""",
    """            import os as _os_hm
            _tune_path = _os_hm.environ.get("VLLM_HUMMING_SM86_TUNE", "")
            if _tune_path and _os_hm.path.exists(_tune_path):
                _custom = json.loads(open(_tune_path).read())
                _key = f"{'nvfp4' if nvfp4 else 'mxfp8'}_{name}_{n}_{k}"
                if _key in _custom:
                    tuning = _custom[_key]
            _allow_sk = _os_hm.environ.get("VLLM_HUMMING_STREAM_K", "0") == "1"
            if not _allow_sk:
                for _, _, kernel_config in tuning:
                    kernel_config["use_stream_k"] = False""",
    "moe_sm90.py Humming SM86 tuning & stream-k toggle",
)

# 9. In-place softcap (models/inkling2/nvidia/model.py) - bit-identical, saves peak logit VRAM
must_replace(
    OPT / "models/inkling2/nvidia/model.py",
    """class Inkling2LogitsProcessor(LogitsProcessor):
    \"\"\"Use the low-M projection while preserving vocab gathering and softcaps.\"\"\"

    def _apply_head(""",
    """class Inkling2LogitsProcessor(LogitsProcessor):
    \"\"\"Use the low-M projection while preserving vocab gathering and softcaps.\"\"\"

    def forward(self, lm_head, hidden_states, embedding_bias=None, skip_gather=False):
        if self.logits_as_input:
            return super().forward(lm_head, hidden_states, embedding_bias, skip_gather)
        logits = self._get_logits(hidden_states, lm_head, embedding_bias, skip_gather)
        if logits is not None:
            if self.soft_cap is not None:
                logits.div_(self.soft_cap).tanh_().mul_(self.soft_cap)
            if self.scale != 1.0:
                logits *= self.scale
        return logits

    def _apply_head(""",
    "model.py in-place softcap",
)

# 10. VLLM_TP4_HIERAR=1, VLLM_TP2_NVLINK=1, and VLLM_PCIE_COMM=1 hooks in cuda_communicator.py
if HAS_COMM:
    p = OPT / "distributed/device_communicators/cuda_communicator.py"
    must_replace(
        p,
        "        logger.info_once(\n            \"Using %s all-reduce backends",
        """        self.tp4_hier = None
        self.tp2_nvl = None
        self.pcie_ce = None
        import os as _os_tp4
        if (self.unique_name or "").startswith("tp"):
            if _os_tp4.environ.get("VLLM_PCIE_COMM", "0") == "1" and 2 <= self.world_size <= 8:
                from .pcie_comm import PCIeCEComm
                self.pcie_ce = PCIeCEComm(self.cpu_group, self.rank, self.world_size, self.device)
                enabled_ar_backends.insert(0, f"TP{self.world_size}_PCIE_CE")
            elif self.world_size == 4 and _os_tp4.environ.get("VLLM_TP4_HIERAR", "0") == "1":
                from .tp4_hierar import TP4HierAllReduce
                _h4 = TP4HierAllReduce(self.cpu_group, self.rank, self.device)
                if _h4.has_pair_p2p:
                    self.tp4_hier = _h4
                    enabled_ar_backends.insert(0, "TP4_HIERAR")
                elif _os_tp4.environ.get("VLLM_PCIE_FALLBACK", "1") == "1":
                    from .pcie_comm import PCIeCEComm
                    self.pcie_ce = PCIeCEComm(self.cpu_group, self.rank, self.world_size, self.device)
                    enabled_ar_backends.insert(0, "TP4_PCIE_CE")
            elif self.world_size == 2 and _os_tp4.environ.get("VLLM_TP2_NVLINK", "0") == "1":
                from .tp2_nvlink import TP2NVLinkComm
                _h2 = TP2NVLinkComm(self.cpu_group, self.rank, self.device)
                if _h2.has_p2p:
                    self.tp2_nvl = _h2
                    enabled_ar_backends.insert(0, "TP2_NVLINK")
                elif _os_tp4.environ.get("VLLM_PCIE_FALLBACK", "1") == "1":
                    from .pcie_comm import PCIeCEComm
                    self.pcie_ce = PCIeCEComm(self.cpu_group, self.rank, self.world_size, self.device)
                    enabled_ar_backends.insert(0, "TP2_PCIE_CE")
        logger.info_once(
            "Using %s all-reduce backends""",
        "cuda_communicator tp4_hier, tp2_nvl & pcie_ce init",
    )
    must_replace(
        p,
        "    def all_reduce(self, input_):",
        """    def all_reduce(self, input_):
        tp4_h = getattr(self, "tp4_hier", None)
        if tp4_h is not None and tp4_h.eligible_ar(input_):
            return tp4_h.all_reduce(input_)
        tp2_n = getattr(self, "tp2_nvl", None)
        if tp2_n is not None and tp2_n.eligible_ar(input_):
            return tp2_n.all_reduce(input_)
        pcie_c = getattr(self, "pcie_ce", None)
        if pcie_c is not None and pcie_c.eligible_ar(input_):
            return pcie_c.all_reduce(input_)""",
        "cuda_communicator tp4_hier, tp2_nvl & pcie_ce all_reduce",
    )
    must_replace(
        p,
        "        if dim == 0 and should_nccl_symm_mem_ag_rs():",
        """        for _attr in ("tp4_hier", "tp2_nvl", "pcie_ce"):
            _comm = getattr(self, _attr, None)
            if _comm is not None and _comm.eligible_ag(input_.contiguous()):
                inp_c = input_.contiguous()
                isz = inp_c.size()
                d = dim if dim >= 0 else dim + inp_c.ndim
                out = _comm.all_gather(inp_c).movedim(0, d)
                return out.reshape(isz[:d] + (self.world_size * isz[d],) + isz[d + 1:])
        if dim == 0 and should_nccl_symm_mem_ag_rs():""",
        "cuda_communicator tp4_hier, tp2_nvl & pcie_ce all_gather",
    )
else:
    print("  skipped [cuda_communicator custom collective hooks] (no --comm-dir)")

# 10b. VLLM_SM86_GEMV=1 selective SM86 Low-M BF16 GEMV in ops/gemv.py
p_gemv = OPT / "models/inkling2/nvidia/ops/gemv.py"
must_replace(
    p_gemv,
    "MAX_M = 16\n_BN, _BK = 32, 256",
    'import os as _os_gv\n_SM86_GEMV = _os_gv.environ.get("VLLM_SM86_GEMV", "0") == "1"\nMAX_M = 16\n_BN, _BK = 32, 256',
    "gemv.py sm86 env",
)
must_replace(
    p_gemv,
    """    if m:
        _gemv_kernel[(triton.cdiv(n, _BN),)](
            x2,
            weight,
            bias,
            out,
            m,
            n,
            k,
            x2.stride(0),
            weight.stride(0),
            out.stride(0),
            HAS_BIAS=bias is not None,
            BN=_BN,
            BK=_BK,
            MP=16,
            num_warps=4,
        )""",
    """    if m:
        if _SM86_GEMV and torch.cuda.get_device_capability(x.device)[0] == 8:
            _bn_s = 32 if (n < 4096 or (out.dtype == torch.float32 and n <= 55000)) else 64
            _gemv_kernel[(triton.cdiv(n, _bn_s),)](
                x2, weight, bias, out, m, n, k,
                x2.stride(0), weight.stride(0), out.stride(0),
                HAS_BIAS=bias is not None, BN=_bn_s, BK=128, MP=16, num_warps=4, num_stages=3,
            )
        else:
            _gemv_kernel[(triton.cdiv(n, _BN),)](
                x2, weight, bias, out, m, n, k,
                x2.stride(0), weight.stride(0), out.stride(0),
                HAS_BIAS=bias is not None, BN=_BN, BK=_BK, MP=16, num_warps=4,
            )""",
    "gemv.py sm86 tuned launch",
)
must_replace(
    p_gemv,
    "        and current_platform.is_device_capability_family(120)\n    )",
    """        and (
            current_platform.is_device_capability_family(120)
            or (
                _SM86_GEMV
                and torch.cuda.get_device_capability(x.device)[0] == 8
                and weight.shape[1] >= 2048
                and (weight.shape[0] >= 4096 or (weight.shape[0] >= 2048 and weight.shape[1] >= 4096))
            )
        )
    )""",
    "gemv.py sm86 selective gate",
)

# 10c. VLLM_MARKOV_FUSED=1: Fused Markov fold_weight@latent + fold_bias + base_logits -> softcap!
p_odsp = OPT / "models/inkling2/nvidia/ops/dspark.py"
p_odsp.write_text(p_odsp.read_text() + """

@triton.jit
def _markov_fused_batch_kernel(
    LAT, FW, FB, BASE, OUT, N, SL, SB, SO, CAP,
    B: tl.constexpr, BN: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    cmask = cols < N
    ks = tl.arange(0, 256)
    fw = tl.load(FW + cols[:, None].to(tl.int64) * 256 + ks[None, :], mask=cmask[:, None], other=0).to(tl.float32)
    fb = tl.load(FB + cols, mask=cmask, other=0).to(tl.float32)
    for b in tl.static_range(B):
        lat = tl.load(LAT + b * SL + ks).to(tl.float32)
        dot = tl.sum(fw * lat[None, :], axis=1)
        base = tl.load(BASE + b * SB + cols, mask=cmask, other=0).to(tl.float32)
        bias_bf16 = (dot + fb).to(tl.bfloat16).to(tl.float32)
        x = (base + bias_bf16) / CAP
        th = tldevice.tanh(x)
        tl.store(OUT + b * SO + cols, (th * CAP).to(tl.bfloat16), mask=cmask)


def markov_fold_softcap(
    latent: torch.Tensor,
    fold_weight: torch.Tensor,
    fold_bias: torch.Tensor,
    base_logits: torch.Tensor,
    cap: float,
) -> torch.Tensor:
    b, r = latent.shape
    n = fold_weight.shape[0]
    assert r == 256 and 1 <= b <= 4 and base_logits.stride(-1) == 1
    out = torch.empty((b, n), dtype=torch.bfloat16, device=latent.device)
    bn = 4 if b <= 2 else (16 if n <= 60000 else 8)
    _markov_fused_batch_kernel[(triton.cdiv(n, bn),)](
        latent, fold_weight, fold_bias, base_logits, out,
        n, latent.stride(0), base_logits.stride(0), out.stride(0), float(cap),
        B=b, BN=bn, num_warps=4,
    )
    return out
""")
print("  appended markov_fold_softcap to models/inkling2/nvidia/ops/dspark.py")

p_dsp = OPT / "models/inkling2/nvidia/dspark.py"
must_replace(
    p_dsp,
    "    add_softcap,\n    markov_gate,",
    "    add_softcap,\n    markov_fold_softcap,\n    markov_gate,",
    "dspark.py import markov_fold_softcap",
)
must_replace(
    p_dsp,
    """    def step(
        self, state: torch.Tensor, prev_tokens: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"One recurrence step; returns the new state and the TP-local bias.\"\"\"
        assert self.fold_weight is not None and self.fold_bias is not None
        inputs = torch.cat([state, self.markov_w1(prev_tokens)], dim=-1)
        weight = self.rnn_proj.weight[:, : 2 * self.markov_rank]
        raw = torch.addmm(context, inputs, weight.T, out_dtype=torch.float32)
        state, latent = markov_gate(raw, state)
        return state, torch.addmm(self.fold_bias, latent, self.fold_weight.T)""",
    """    def step_latent(
        self, state: torch.Tensor, prev_tokens: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = torch.cat([state, self.markov_w1(prev_tokens)], dim=-1)
        weight = self.rnn_proj.weight[:, : 2 * self.markov_rank]
        raw = torch.addmm(context, inputs, weight.T, out_dtype=torch.float32)
        return markov_gate(raw, state)

    def step(
        self, state: torch.Tensor, prev_tokens: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"One recurrence step; returns the new state and the TP-local bias.\"\"\"
        assert self.fold_weight is not None and self.fold_bias is not None
        state, latent = self.step_latent(state, prev_tokens, context)
        return state, torch.addmm(self.fold_bias, latent, self.fold_weight.T)""",
    "dspark.py step_latent",
)
must_replace(
    p_dsp,
    """    def markov_logits(
        self, base_logits: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        \"\"\"Full-vocab softcapped logits.\"\"\"
        logits = add_softcap(base_logits, bias, self.config.final_logit_softcapping)
        logits = tensor_model_parallel_all_gather(logits)
        return logits[:, : self.config.vocab_size]""",
    """    def markov_logits(
        self, base_logits: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        \"\"\"Full-vocab softcapped logits.\"\"\"
        logits = add_softcap(base_logits, bias, self.config.final_logit_softcapping)
        logits = tensor_model_parallel_all_gather(logits)
        return logits[:, : self.config.vocab_size]

    def markov_step_and_logits(
        self,
        state: torch.Tensor,
        prev_tokens: torch.Tensor,
        context: torch.Tensor,
        base_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mh = self.model.markov_head
        assert mh.fold_weight is not None and mh.fold_bias is not None
        state, latent = mh.step_latent(state, prev_tokens, context)
        logits = markov_fold_softcap(
            latent, mh.fold_weight, mh.fold_bias, base_logits, self.config.final_logit_softcapping
        )
        logits = tensor_model_parallel_all_gather(logits)
        return state, logits[:, : self.config.vocab_size]""",
    "dspark.py markov_step_and_logits",
)

p_spec = OPT / "models/inkling2/speculator.py"
must_replace(
    p_spec,
    "import torch\nimport torch.nn as nn",
    'import os as _os_mk\nimport torch\nimport torch.nn as nn\n_MARKOV_FUSED = _os_mk.environ.get("VLLM_MARKOV_FUSED", "0") == "1"',
    "speculator.py markov fused env",
)
must_replace(
    p_spec,
    """        for i in range(n_spec):
            state, bias = self.model.markov_step(state, prev, context[i])
            if self.draft_logits is None:
                prev = self.model.markov_argmax(base_logits[:, i], bias)
            else:
                logits = self.model.markov_logits(base_logits[:, i], bias)
                prev = self._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            self.draft_tokens[:num_reqs, i] = prev""",
    """        _use_mf = _MARKOV_FUSED and self.draft_logits is not None and 1 <= num_reqs <= 4 and self.model.config.markov_rank == 256
        for i in range(n_spec):
            if _use_mf:
                state, logits = self.model.markov_step_and_logits(state, prev, context[i], base_logits[:, i])
                prev = self._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            else:
                state, bias = self.model.markov_step(state, prev, context[i])
                if self.draft_logits is None:
                    prev = self.model.markov_argmax(base_logits[:, i], bias)
                else:
                    logits = self.model.markov_logits(base_logits[:, i], bias)
                    prev = self._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            self.draft_tokens[:num_reqs, i] = prev""",
    "speculator.py markov fused dispatch",
)

# 11. VLLM_KV_MARGIN_FLOOR_MB (v1/worker/extensible_kv_cache.py)
must_replace(
    OPT / "v1/worker/extensible_kv_cache.py",
    "KV_CACHE_MARGIN_FLOOR_BYTES = (3 if current_platform.is_rocm() else 1) << 30",
    'import os as _os_kvm\nKV_CACHE_MARGIN_FLOOR_BYTES = (int(_os_kvm.environ["VLLM_KV_MARGIN_FLOOR_MB"]) << 20) if _os_kvm.environ.get("VLLM_KV_MARGIN_FLOOR_MB") else ((3 if current_platform.is_rocm() else 1) << 30)',
    "extensible_kv_cache margin floor",
)

# 12. VLLM_ALIGN_MODE (moe_align_block_size.py) - default 'cuda' (native _moe_C); 'auto'/'parallel' uses lulakien's Triton
lk_align = (LK / "moe_align_block_size.py").read_text()
# Extract helper functions from lulakien's moe_align_block_size.py starting at '# sm8x patch:'
align_helpers = lk_align[lk_align.index("# sm8x patch:"):]
p = OPT / "model_executor/layers/fused_moe/moe_align_block_size.py"
must_replace(
    p,
    "from vllm.triton_utils import triton",
    "import os as _os_al\nfrom vllm.triton_utils import tl, triton",
    "moe_align imports",
)
must_replace(
    p,
    """    ops.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        expert_map if ignore_invalid_experts else None,
        scatter_idx,
    )""",
    """    _amode = _os_al.environ.get("VLLM_ALIGN_MODE", "cuda")
    if _amode != "cuda" and _needs_portable_align(topk_ids.device):
        _n = topk_ids.numel()
        _fn = _moe_align_block_size_parallel if (_amode == "parallel" or (_amode == "auto" and _n >= 2048)) else _moe_align_block_size_triton
        _fn(topk_ids, num_experts, block_size, sorted_ids, expert_ids, num_tokens_post_pad,
            expert_map if ignore_invalid_experts else None, scatter_idx)
    else:
        ops.moe_align_block_size(
            topk_ids,
            num_experts,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            expert_map if ignore_invalid_experts else None,
            scatter_idx,
        )""",
    "moe_align dispatch",
)
p.write_text(p.read_text() + "\n\n" + align_helpers)
print("  appended Triton moe_align helpers")

# Compile-check EVERY modified python file!
check_files = [
    "models/inkling/nvidia/sconv_swa_attn.py",
    "models/inkling2/nvidia/ops/sconv.py",
    "models/inkling/nvidia/ops/sconv.py",
    "models/inkling2/nvidia/ops/skinny_gemm.py",
    "models/inkling2/nvidia/ops/e4m3.py",
    "models/inkling2/nvidia/loop.py",
    "models/inkling2/nvidia/sconv.py",
    "models/inkling2/nvidia/ops/attn_res.py",
    "models/inkling2/nvidia/ops/attention_sm90.py",
    "models/inkling2/nvidia/attention.py",
    "models/inkling2/nvidia/ops/attention.py",
    "models/inkling2/nvidia/ops/moe_sm90.py",
    "models/inkling2/nvidia/model.py",
    "models/inkling2/nvidia/ops/gemv.py",
    "models/inkling2/nvidia/ops/dspark.py",
    "models/inkling2/nvidia/dspark.py",
    "models/inkling2/speculator.py",
    "v1/worker/extensible_kv_cache.py",
    "model_executor/layers/fused_moe/moe_align_block_size.py",
]
if HAS_COMM:
    check_files.extend([
        "distributed/device_communicators/tp4_hierar.py",
        "distributed/device_communicators/tp2_nvlink.py",
        "distributed/device_communicators/cuda_communicator.py",
    ])
    if HAS_PCIE_COMM:
        check_files.append("distributed/device_communicators/pcie_comm.py")
for rel in check_files:
    py_compile.compile(str(OPT / rel), doraise=True)
print(f"ALL {len(check_files)} OVERLAY FILES COMPILED CLEANLY!")
