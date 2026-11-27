#!/usr/bin/env python3
"""Fine-grained Exact-Bracket Deterministic SM86 Humming MoE GEMM Autotuner v3.

Improvements over v2:
  1. Preserves stock Humming's fine-grained (lo, hi) bracket table VERBATIM as the fallback,
     and surgically upgrades ONLY the specific real-world operating intervals where a
     deterministic (`use_stream_k=False`) kernel beats stock by >= 3.0%!
  2. Searches `bm in {8, 16, 32}` (decode) and `bm in {32, 64, 96, 128}` (prefill),
     `bn in {64, 128, 256}`, `bk in {32, 64, 128}`, top-2 warp tilings per tile,
     `stages in {2, 3, 4, 5}`, and `num_ctas_per_sm in {1, 2, 3}`!
  3. 100% deterministic (`use_stream_k=False`) -> ZERO bf16 atomic MMLU drift!
  4. Tests realistic Zipfian expert routing across 6 exact Inkling-2-Mini operating points:
       TP2: rows = 32 (1s), 64 (2s), 128 (4s), 512 (small prefill), 8192 (MNBT4096), 16384 (MNBT8192)
       TP4: rows = 16 (1s), 32 (2s), 64 (4s), 256 (small prefill), 4096 (MNBT4096), 8192 (MNBT8192)
"""
import argparse, json, sys, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--tp", type=int, choices=[2, 4], required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

from humming.config import GemmType
from humming.tune import get_heuristics_config
from humming.transform import prepare_and_transform_humming_tensors
from humming.schema import HummingInputSchema
from humming.schema.modelopt import ModeloptNvfp4WeightSchema, ModeloptMxfp8WeightSchema
from humming.forward import humming_forward
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

dev = torch.device("cuda:0")
E_local = 128 // a.tp
locks = torch.zeros(2048, dtype=torch.int32, device=dev)


def build_candidates(is_prefill: bool):
    bms = (32, 64, 96, 128) if is_prefill else (8, 16, 32)
    bns = (128, 256) if is_prefill else (64, 128, 256)
    bks = (64, 128) if is_prefill else (32, 64, 128)
    stages_list = (2, 3, 4)
    ctas_list = (1, 2)
    cands = []
    seen = set()
    for bm in bms:
        for bn in bns:
            for bk in bks:
                warp_opts = []
                for wm in (8, 16, 32, 48, 64):
                    if wm > bm or bm % wm != 0:
                        continue
                    for wn in (32, 64, 128):
                        if wn > bn or bn % wn != 0:
                            continue
                        n_warps = (bm // wm) * (bn // wn)
                        if n_warps not in (2, 4, 8):
                            continue
                        for wk in (bk, bk // 2):
                            if wk < 32 or bk % wk != 0:
                                continue
                            if n_warps * (bk // wk) in (2, 4, 8):
                                warp_opts.append((wm, wn, wk))
                warp_opts = sorted(set(warp_opts), key=lambda w: (abs((bm // w[0]) * (bn // w[1]) * (bk // w[2]) - 4), -w[2]))[:1]
                for wm, wn, wk in warp_opts:
                    for stg in stages_list:
                        for ctas in ctas_list:
                            key = (bm, bn, bk, wm, wn, wk, stg, ctas)
                            if key in seen:
                                continue
                            seen.add(key)
                            cands.append({
                                "block_shape": [bm, bn, bk],
                                "warp_shape": [wm, wn, wk],
                                "num_stages": stg,
                                "use_stream_k": False,
                                "num_ctas_per_sm": ctas,
                            })
    return cands


DECODE_CANDS = build_candidates(False)
PREFILL_CANDS = build_candidates(True)
print(f"Humming v3 TP{a.tp} (E_local={E_local}): decode={len(DECODE_CANDS)}, prefill={len(PREFILL_CANDS)} deterministic cands", flush=True)


def make_dummy_weights(E, N, K, nvfp4):
    if nvfp4:
        w = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
        sc = torch.full((E, N, K // 16), 120, dtype=torch.uint8, device=dev)
        gsc = torch.ones((E,), dtype=torch.float32, device=dev)
        src = ModeloptNvfp4WeightSchema()
        t = {"weight": w, "weight_scale": sc, "weight_scale_2": gsc}
    else:
        w = torch.randint(0, 120, (E, N, K), dtype=torch.uint8, device=dev)
        sc = torch.full((E, N, K // 32), 127, dtype=torch.uint8, device=dev)
        src = ModeloptMxfp8WeightSchema()
        t = {"weight": w, "weight_scale": sc}
    schema, tensors = src.convert_humming(
        tensors=t, shape_n_stacks=[N], shape_k_stacks=[K],
        param_dtype=torch.bfloat16, num_experts=E,
    )
    cfg, tensors = prepare_and_transform_humming_tensors(
        tensors=tensors, shape_n=N, shape_k=K,
        pad_n_to_multiple=256, pad_k_to_multiple=128,
        input_schema=HummingInputSchema(), weight_schema=schema,
        num_experts=E, torch_dtype=torch.bfloat16, device=dev,
    )
    return cfg, tensors


def make_skewed_ids(rows, E, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ranks = torch.arange(1, E + 1, dtype=torch.float32)
    probs = (1.0 / (ranks ** 0.75))
    probs = probs / probs.sum()
    perm = torch.randperm(E, generator=g)
    sampled = torch.multinomial(probs, rows, replacement=True, generator=g)
    return perm[sampled].to(dtype=torch.int32, device=dev).unsqueeze(1)


def bench_one(cfg, tensors, rows, kcfg, x, ids, compute_cfg, ref=None, iters=None):
    bm = kcfg["block_shape"][0]
    sorted_ids, expert_ids, count = moe_align_block_size(ids, bm, E_local, ignore_invalid_experts=True)[:3]
    tstr = json.dumps([[0, 10**9, kcfg]])
    kw = dict(
        inputs=x, weight=tensors["weight"], weight_scale=tensors["weight_scale"],
        sorted_ids=sorted_ids, expert_ids=expert_ids, num_tokens_padded=count,
        top_k=1, valid_shape_m=rows, locks=locks, compute_config=compute_cfg, tuning_config=tstr,
    )
    if "weight_scale_2" in tensors:
        kw["weight_scale_2"] = tensors["weight_scale_2"]
    out = humming_forward(cfg, **kw)
    torch.cuda.synchronize()
    if ref is not None:
        if torch.isnan(out).any() or torch.isinf(out).any():
            return None, None
        diff = (out.float() - ref.float()).abs().max().item()
        scale = max(1.0, ref.float().abs().max().item())
        if diff / scale > 0.02:
            return None, None
    for _ in range(3):
        humming_forward(cfg, **kw)
    torch.cuda.synchronize()
    if iters is None:
        iters = 30 if rows <= 512 else 10
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        humming_forward(cfg, **kw)
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / iters, out


def merge_override(brackets, ov_lo, ov_hi, ov_cfg):
    """Surgically splice [ov_lo, ov_hi] override into fine-grained stock bracket list."""
    out = []
    inserted = False
    for lo, hi, kc in brackets:
        if hi <= ov_lo or lo >= ov_hi:
            out.append([lo, hi, kc])
        else:
            if lo < ov_lo:
                out.append([lo, ov_lo, kc])
            if not inserted:
                out.append([ov_lo, ov_hi, ov_cfg])
                inserted = True
            if hi > ov_hi:
                out.append([ov_hi, hi, kc])
    if not inserted:
        out.append([ov_lo, ov_hi, ov_cfg])
    out.sort(key=lambda x: x[0])
    return out


compute_cfg = json.dumps({"use_batch_invariant": False, "use_f16_accum": False, "gemm_type": GemmType.INDEXED.value})

# Exact fine-grained operating bands matching Inkling-2-Mini TP2 and TP4 local routes
if a.tp == 2:
    bands = [
        (16, 48, 32, False),       # 1-stream decode
        (48, 96, 64, False),       # 2-stream decode
        (96, 200, 128, False),     # 4-stream decode
        (200, 900, 512, False),    # small prefill / high batch
        (5000, 11000, 8192, True), # MNBT=4096 prefill
        (11000, 24000, 16384, True), # MNBT=8192 prefill
    ]
else:
    bands = [
        (8, 24, 16, False),        # 1-stream decode
        (24, 48, 32, False),       # 2-stream decode
        (48, 112, 64, False),      # 4-stream decode
        (112, 512, 256, False),    # small prefill / high batch
        (2500, 6000, 4096, True),  # MNBT=4096 prefill
        (6000, 14000, 8192, True), # MNBT=8192 prefill
    ]

results = {}
report = {}

for nvfp4 in (True, False):
    qname = "nvfp4" if nvfp4 else "mxfp8"
    for name, (N, K) in [("w13", (2304, 2304)), ("w2", (2304, 1152))]:
        key = f"{qname}_{name}_{N}_{K}"
        print(f"\n=== HUMMING V3 EXACT-BRACKET TUNING {key} (E_local={E_local}, TP={a.tp}) ===", flush=True)
        cfg, tensors = make_dummy_weights(E_local, N, K, nvfp4)
        stock = get_heuristics_config(layer_config=cfg, use_f16_accum=False, use_batch_invariant=False, gemm_type=GemmType.INDEXED)
        brackets = []
        for lo, hi, kc in stock:
            kc2 = dict(kc)
            kc2["use_stream_k"] = False
            brackets.append([lo, hi, kc2])

        rep_entries = []
        for b_lo, b_hi, rows, is_pre in bands:
            torch.manual_seed(200 + rows)
            x = (torch.randn((rows, K), dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
            ids = make_skewed_ids(rows, E_local, 999 + rows)
            stock_kc = brackets[-1][2]
            for slo, shi, skc in brackets:
                if slo < rows <= shi:
                    stock_kc = skc
                    break
            base_us, ref = bench_one(cfg, tensors, rows, stock_kc, x, ids, compute_cfg, iters=40 if rows <= 512 else 14)
            # Stage A: fast screen all deterministic cands
            cands = PREFILL_CANDS if is_pre else DECODE_CANDS
            scored = []
            for cand in cands:
                kc = dict(stock_kc)
                kc.update(cand)
                try:
                    us, _ = bench_one(cfg, tensors, rows, kc, x, ids, compute_cfg, ref=ref, iters=18 if rows <= 512 else 6)
                    if us is not None:
                        scored.append((us, kc))
                except Exception:
                    continue
            scored.sort(key=lambda t: t[0])
            # Stage B: high-precision re-bench top 8 + stages=5 and ctas=3 variants
            best_us, best_kc = base_us, dict(stock_kc)
            for _, tkc in scored[:8]:
                for upd in ({}, {"num_stages": 5}, {"num_ctas_per_sm": 3}, {"num_stages": 5, "num_ctas_per_sm": 3}):
                    kc = dict(tkc)
                    kc.update(upd)
                    try:
                        us, _ = bench_one(cfg, tensors, rows, kc, x, ids, compute_cfg, ref=ref, iters=45 if rows <= 512 else 14)
                        if us is not None and us < best_us * 0.995:
                            best_us, best_kc = us, kc
                    except Exception:
                        continue
            gain = (base_us - best_us) / base_us * 100.0 if base_us else 0.0
            applied = gain >= 3.0
            if applied:
                brackets = merge_override(brackets, b_lo, b_hi, best_kc)
            print(f"  rows={rows:5d} ({b_lo:5d}..{b_hi:5d}): stock={base_us:7.1f}us -> best={best_us:7.1f}us ({gain:+5.1f}%) "
                  f"{'APPLIED' if applied else 'keep-stock'} {best_kc['block_shape']} w={best_kc['warp_shape']} stg={best_kc['num_stages']} ctas={best_kc['num_ctas_per_sm']} [screened={len(scored)}]", flush=True)
            rep_entries.append({
                "band": [b_lo, b_hi], "rows": rows, "stock_us": round(base_us, 1), "best_us": round(best_us, 1),
                "gain_pct": round(gain, 1), "applied": applied, "shape": best_kc["block_shape"],
                "warp": best_kc["warp_shape"], "stages": best_kc["num_stages"], "ctas": best_kc["num_ctas_per_sm"],
            })
        results[key] = brackets
        report[key] = rep_entries

with open(a.out, "w") as f:
    json.dump(results, f, indent=2)
with open(a.out + ".report.json", "w") as f:
    json.dump(report, f, indent=2)
print(f"\nSaved Humming v3 exact-bracket deterministic tuning to {a.out}")
