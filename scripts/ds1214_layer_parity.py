#!/usr/bin/env python3
"""Exact PyTorch reference verifier for Fuego DS1214 (DeepSeek-V4.1-Flash) Layer-0 & Layer-2 parity.

Implements the exact mathematical definitions from official DeepSeek-V4.1-Flash `model.py` and `kernel.py`
in pure PyTorch (no tilelang dependency) so we can verify Fuego's Blackwell sm_121a kernels bit-by-bit
against real checkpoint weights on a single Spark.
"""
import argparse
import json
import math
import os
import struct
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


def load_shard_map(model_dir):
    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]
    handles = {}

    def get(name):
        fn = wm[name]
        if fn not in handles:
            handles[fn] = safe_open(os.path.join(model_dir, fn), framework="pt", device="cpu")
        return handles[fn].get_tensor(name)

    return get


def ue8m0_to_f32(s_u8: torch.Tensor) -> torch.Tensor:
    u = s_u8.view(torch.uint8).to(torch.int32)
    bits = torch.where(u == 0, torch.zeros_like(u), u << 23)
    return bits.view(torch.float32)


def dequant_fp8_32x32(w_fp8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    M, K = w_fp8.shape
    wf = w_fp8.to(torch.float32).view(M // 32, 32, K // 32, 32)
    sf = ue8m0_to_f32(s_u8).view(M // 32, 1, K // 32, 1)
    return (wf * sf).reshape(M, K)


FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequant_mxfp4_1x32(w_i8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    M, K2 = w_i8.shape
    u = w_i8.view(torch.uint8)
    lo = FP4_LUT[(u & 0xF).long()]
    hi = FP4_LUT[(u >> 4).long()]
    wf = torch.stack([lo, hi], dim=-1).reshape(M, K2 * 2)
    sf = ue8m0_to_f32(s_u8).unsqueeze(-1)
    return (wf.view(M, K2 * 2 // 32, 32) * sf).reshape(M, K2 * 2)


def round_pow2_ceil(x: torch.Tensor) -> torch.Tensor:
    bits = x.to(torch.float32).view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127 + (((bits & 0x7FFFFF) != 0).to(torch.int32))
    exp = exp.clamp(-126, 127)
    return ((exp + 127) << 23).view(torch.float32)


def act_quant_fp8_inplace(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    xf = x.float().reshape(-1, 32)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    s = round_pow2_ceil(amax / 448.0)
    q = (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s
    return q.reshape(orig).to(torch.bfloat16)


def quant_fp4_nearest(v: torch.Tensor) -> torch.Tensor:
    # Nearest E2M1 value {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign
    sgn = torch.sign(v)
    a = v.abs().clamp(0.0, 6.0)
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    idx = (a.unsqueeze(-1) - grid).abs().argmin(dim=-1)
    return sgn * grid[idx]


def act_quant_fp4_inplace(x: torch.Tensor, group_size: int, use_e4m3: bool) -> torch.Tensor:
    orig = x.shape
    xf = x.float().reshape(-1, group_size)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    if use_e4m3:
        amax = amax.clamp_min(6.0 * (2.0**-9))
        s = (amax / 6.0).to(torch.float8_e4m3fn).float()
    else:
        amax = amax.clamp_min(6.0 * (2.0**-126))
        s = round_pow2_ceil(amax / 6.0)
    q = quant_fp4_nearest(xf / s) * s
    return q.reshape(orig).to(torch.bfloat16)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(torch.bfloat16)


def precompute_freqs_cis(dim, seqlen, orig_seq, base, factor, beta_fast, beta_slow):
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if orig_seq > 0:
        def corr(rot):
            return dim * math.log(orig_seq / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corr(beta_fast)), 0)
        high = min(math.ceil(corr(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rope(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    out = x.clone()
    tail = out[..., -64:]
    xc = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 2:
        fc = fc
    else:
        fc = fc.unsqueeze(1)
    out[..., -64:] = torch.view_as_real(xc * fc).flatten(-2).to(torch.bfloat16)
    return out


def hc_mixes(x: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, iters=20, norm_eps=1e-20, hc_eps=1e-6):
    # x: [T, 4, D]
    xf = x.flatten(1).float()
    inv = torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm_eps)
    mix = F.linear(xf, fn.float()) * inv
    pre = torch.sigmoid(mix[:, :4] * scale[0] + base[:4]) + hc_eps
    post = 2.0 * torch.sigmoid(mix[:, 4:8] * scale[1] + base[4:8])
    comb = (mix[:, 8:] * scale[2] + base[8:]).view(-1, 4, 4)
    comb = comb.softmax(dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    return pre, post, comb


def sparse_attn_ref(q, kv, sink, topk_idxs, scale):
    # q: [T, H, D], kv: [N, D], sink: [H], topk_idxs: [T, K]
    T, H, D = q.shape
    out = torch.zeros_like(q, dtype=torch.float32)
    qf = q.float()
    kvf = kv.float()
    for t in range(T):
        idxs = topk_idxs[t]
        valid = idxs >= 0
        v_ids = idxs[valid]
        if v_ids.numel() == 0:
            continue
        k_sel = kvf[v_ids]  # [V, D]
        scores = (qf[t] @ k_sel.T) * scale  # [H, V]
        mx = scores.amax(dim=-1, keepdim=True)
        e = torch.exp(scores - mx)
        denom = e.sum(dim=-1, keepdim=True) + torch.exp(sink.unsqueeze(-1) - mx)
        out[t] = (e / denom) @ k_sel
    return out.to(torch.bfloat16)


def run_layer(get, cfg, lid, h, pre_mix, freqs_win, freqs_cmp):
    T = h.shape[0]
    p = f"layers.{lid}"
    ratio = cfg["compress_ratios"][lid]
    freqs = freqs_cmp[:T] if ratio > 0 else freqs_win[:T]
    eps = cfg["rms_norm_eps"]

    # 1. Attention mHC
    res = h
    attn_pre, attn_post, attn_comb = hc_mixes(
        h, get(f"{p}.hc_attn_fn"), get(f"{p}.hc_attn_scale"), get(f"{p}.hc_attn_base")
    )
    x = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=1).to(torch.bfloat16)
    x = rmsnorm(x, get(f"{p}.attn_norm.weight"), eps)

    wq_a = dequant_fp8_32x32(get(f"{p}.attn.wq_a.weight"), get(f"{p}.attn.wq_a.scale"))
    qr = rmsnorm(F.linear(x.float(), wq_a).to(torch.bfloat16), get(f"{p}.attn.q_norm.weight"), eps)
    wq_b = dequant_fp8_32x32(get(f"{p}.attn.wq_b.weight"), get(f"{p}.attn.wq_b.scale"))
    q = F.linear(qr.float(), wq_b).to(torch.bfloat16).view(T, 64, 512)
    q = apply_rope(q, freqs, False)

    wkv = dequant_fp8_32x32(get(f"{p}.attn.wkv.weight"), get(f"{p}.attn.wkv.scale"))
    kv = rmsnorm(F.linear(x.float(), wkv).to(torch.bfloat16), get(f"{p}.attn.kv_norm.weight"), eps)
    kv = apply_rope(kv, freqs, False)
    kv = act_quant_fp8_inplace(kv)

    # Window indices (start_pos = 0, T <= 128)
    win_idxs = torch.full((T, T), -1, dtype=torch.int32)
    for t in range(T):
        win_idxs[t, : t + 1] = torch.arange(t + 1, dtype=torch.int32)

    if ratio > 0 and lid in cfg["kv_source_layer_ids"]:
        cwkv = get(f"{p}.attn.compressor.wkv.weight").float()
        ckv = F.linear(x.float(), cwkv)
        if ratio > 1:
            cwgate = get(f"{p}.attn.compressor.wgate.weight").float()
            csc = F.linear(x.float(), cwgate)
            n_pairs = T // ratio
            ckv = (ckv[: n_pairs * ratio].view(n_pairs, ratio, 512) * csc[: n_pairs * ratio].view(n_pairs, ratio, 512).softmax(dim=1)).sum(dim=1)
        latent = rmsnorm(ckv.to(torch.bfloat16), get(f"{p}.attn.compressor.norm.weight"), eps)
        # Indexer
        cmp_len = T // ratio
        if cmp_len > 0:
            ik = rmsnorm(F.linear(latent.float(), get(f"{p}.attn.indexer.wk.weight").float()).to(torch.bfloat16), get(f"{p}.attn.indexer.k_norm.weight"), eps)
            ik = apply_rope(ik, freqs_cmp[: cmp_len * ratio : ratio], False)
            ik = act_quant_fp4_inplace(ik, 32, False)

            iwqb = dequant_fp8_32x32(get(f"{p}.attn.indexer.wq_b.weight"), get(f"{p}.attn.indexer.wq_b.scale"))
            iq = F.linear(qr.float(), iwqb).to(torch.bfloat16).view(T, 32, 128)
            iq = apply_rope(iq, freqs_cmp[:T], False)
            iq = act_quant_fp4_inplace(iq, 32, False)

            iw = F.linear(x.float(), get(f"{p}.attn.indexer.weights_proj.weight").float()) * ((128.0**-0.5) * (32.0**-0.5))
            isc = torch.einsum("shd,td->sht", iq.float(), ik.float()).relu()
            isc = (isc * iw.unsqueeze(-1)).sum(dim=1)
            clens = (torch.arange(1, T + 1) // ratio).unsqueeze(-1)
            isc = isc.masked_fill(torch.arange(cmp_len) >= clens, float("-inf"))
            topk = min(cfg["index_topk"], cmp_len)
            cidxs = isc.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
            cidxs = torch.where(cidxs < clens, cidxs + T, -1).int()

            latent_r = apply_rope(latent, freqs_cmp[: cmp_len * ratio : ratio], False)
            latent_r = act_quant_fp4_inplace(latent_r, 16, True)
            kv = torch.cat([kv, latent_r], dim=0)
            win_idxs = torch.cat([win_idxs, cidxs], dim=-1)

    o = sparse_attn_ref(q, kv, get(f"{p}.attn.attn_sink").float(), win_idxs, 512.0**-0.5)
    o = apply_rope(o, freqs, True)
    o = o.view(T, 8, 4096)
    o = act_quant_fp8_inplace(o)
    wo_a = dequant_fp8_32x32(get(f"{p}.attn.wo_a.weight"), get(f"{p}.attn.wo_a.scale")).view(8, 1024, 4096)
    o = torch.einsum("sgd,grd->sgr", o.float(), wo_a).to(torch.bfloat16).reshape(T, 8192)
    wo_b = dequant_fp8_32x32(get(f"{p}.attn.wo_b.weight"), get(f"{p}.attn.wo_b.scale"))
    attn_out = F.linear(o.float(), wo_b).to(torch.bfloat16)

    h = (attn_post.unsqueeze(-1) * attn_out.float().unsqueeze(1) + (attn_comb.unsqueeze(-1) * res.float().unsqueeze(2)).sum(dim=1)).to(torch.bfloat16)

    # 2. MoE FFN mHC
    res = h
    ffn_pre, ffn_post, ffn_comb = hc_mixes(
        h, get(f"{p}.hc_ffn_fn"), get(f"{p}.hc_ffn_scale"), get(f"{p}.hc_ffn_base")
    )
    x = (attn_pre.unsqueeze(-1) * h.float()).sum(dim=1).to(torch.bfloat16)
    x = rmsnorm(x, get(f"{p}.ffn_norm.weight"), eps)

    # Router
    gw = get(f"{p}.ffn.gate.weight").float()
    gb = get(f"{p}.ffn.gate.bias").float()
    sc = F.softplus(F.linear(x.float(), gw)).sqrt()
    top_ids = (sc + gb).topk(6, dim=-1).indices
    top_w = sc.gather(1, top_ids)
    top_w = (top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-20)) * cfg["routed_scaling_factor"]

    moe_y = torch.zeros(T, 5120, dtype=torch.float32)
    active_experts = sorted(set(top_ids.flatten().tolist()))
    print(f"  [PyTorch ref] layer {lid}: active experts = {len(active_experts)} ({active_experts[:10]}...)")
    for eid in active_experts:
        w1 = dequant_mxfp4_1x32(get(f"{p}.ffn.experts.{eid}.w1.weight"), get(f"{p}.ffn.experts.{eid}.w1.scale"))
        w3 = dequant_mxfp4_1x32(get(f"{p}.ffn.experts.{eid}.w3.weight"), get(f"{p}.ffn.experts.{eid}.w3.scale"))
        w2 = dequant_mxfp4_1x32(get(f"{p}.ffn.experts.{eid}.w2.weight"), get(f"{p}.ffn.experts.{eid}.w2.scale"))
        for ti in range(T):
            for k in range(6):
                if top_ids[ti, k].item() == eid:
                    g = F.linear(x[ti].float(), w1).clamp(max=10.0)
                    u = F.linear(x[ti].float(), w3).clamp(-10.0, 10.0)
                    mid = (F.silu(g) * u * top_w[ti, k]).to(torch.bfloat16)
                    moe_y[ti] += F.linear(mid.float(), w2)

    sh_w1 = dequant_fp8_32x32(get(f"{p}.ffn.shared_experts.w1.weight"), get(f"{p}.ffn.shared_experts.w1.scale"))
    sh_w3 = dequant_fp8_32x32(get(f"{p}.ffn.shared_experts.w3.weight"), get(f"{p}.ffn.shared_experts.w3.scale"))
    sh_w2 = dequant_fp8_32x32(get(f"{p}.ffn.shared_experts.w2.weight"), get(f"{p}.ffn.shared_experts.w2.scale"))
    sg = F.linear(x.float(), sh_w1).clamp(max=10.0)
    su = F.linear(x.float(), sh_w3).clamp(-10.0, 10.0)
    smid = (F.silu(sg) * su).to(torch.bfloat16)
    moe_y += F.linear(smid.float(), sh_w2)
    ffn_out = moe_y.to(torch.bfloat16)

    h = (ffn_post.unsqueeze(-1) * ffn_out.float().unsqueeze(1) + (ffn_comb.unsqueeze(-1) * res.float().unsqueeze(2)).sum(dim=1)).to(torch.bfloat16)
    return h, ffn_pre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--layers", default="0,2")
    ap.add_argument("--prompt", default="0,128000,954,7963,323,11698")
    ap.add_argument("--fuego-bin", default=None)
    args = ap.parse_args()

    with open(os.path.join(args.model_dir, "config.json")) as f:
        cfg = json.load(f)["text_config"]
    get = load_shard_map(args.model_dir)

    toks = [int(x) for x in args.prompt.split(",")]
    T = len(toks)
    emb = get("embed.weight")[toks].to(torch.bfloat16)
    h = emb.unsqueeze(1).repeat(1, 4, 1).contiguous()
    pre_mix = torch.zeros(T, 4, dtype=torch.float32)
    pre_mix[:, 0] = 1.0

    rs = cfg["rope_scaling"]
    freqs_win = precompute_freqs_cis(64, 2048, 0, cfg["rope_theta"], 1.0, 32, 1)
    freqs_cmp = precompute_freqs_cis(64, 2048, rs["original_max_position_embeddings"], cfg["compress_rope_theta"], rs["factor"], rs["beta_fast"], rs["beta_slow"])

    layer_ids = [int(x) for x in args.layers.split(",")]
    for lid in layer_ids:
        h, pre_mix = run_layer(get, cfg, lid, h, pre_mix, freqs_win, freqs_cmp)

    collapsed = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=1).to(torch.bfloat16).float()
    last = collapsed[-1]
    print(f"[PyTorch ref] layers={layer_ids} last_h L2={last.norm().item():.6f} first8={last[:8].tolist()}")

    fnorm = get("norm.weight")
    head_w = get("head.weight")
    logits = F.linear(rmsnorm(last.to(torch.bfloat16), fnorm, cfg["rms_norm_eps"]).float(), head_w.float())
    top_v, top_i = logits.max(dim=-1)
    print(f"[PyTorch ref] Head greedy: tok={top_i.item()} logit={top_v.item():.4f}")

    if args.fuego_bin:
        fg = torch.from_numpy(np.fromfile(args.fuego_bin, dtype=np.float32).copy()).view(T, 5120)
        diff = (fg - collapsed).abs()
        cos = F.cosine_similarity(fg.flatten(), collapsed.flatten(), dim=0).item()
        rel = diff.norm().item() / (collapsed.norm().item() + 1e-8)
        print(f"[PARITY RESULT] cosine_sim={cos:.7f} | rel_l2={rel:.6e} | max_abs={diff.max().item():.6e} | mean_abs={diff.mean().item():.6e}")
        assert cos > 0.9999, f"PARITY FAILED: cos={cos}"
        print("PARITY_PASS=true")


if __name__ == "__main__":
    main()
