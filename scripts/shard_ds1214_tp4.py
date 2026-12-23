#!/usr/bin/env python3
"""Pre-shard DeepSeek-V4.1-Flash (DS1214) official checkpoint into fast TP4/TP8 Fuego safetensors packs.

Reads one layer shard at a time (peak RAM < 8 GB), slices every attention/MoE/shared/head tensor for
each rank, packs all 384 (or 128 DSpark) MXFP4 experts contiguously into 6 tensors per layer, and
writes standard safetensors files + model.safetensors.index.json per rank.
Loading all 40 layers + 3 DSpark layers from a pre-sharded pack takes ~12s per Spark!
"""
import argparse
import json
import os
import shutil
import struct
import time
import numpy as np


def read_safetensors_header(path):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    hdr.pop("__metadata__", None)
    return 8 + hlen, hdr


def write_safetensors(path, tensors):
    """tensors: dict[name -> (dtype_str, shape_list, bytes_or_bytearray)]"""
    header = {}
    offset = 0
    ordered = sorted(tensors.items())
    for name, (dtype, shape, raw) in ordered:
        n = len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n]}
        offset += n
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hbytes) % 8)) % 8
    hbytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for _, (_, _, raw) in ordered:
            f.write(raw)


def slice_rows_bytes(raw, row_bytes, r0, nr):
    return raw[r0 * row_bytes : (r0 + nr) * row_bytes]


def slice_cols_bytes(raw, rows, full_row_bytes, c0, nc):
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, full_row_bytes)
    return np.ascontiguousarray(arr[:, c0 : c0 + nc]).tobytes()


def dtype_itemsize(dt):
    return {"F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "U8": 1}[dt]


def shard_layer(src_path, prefix, n_experts, cfg, tp_size, out_dirs, weight_maps, shard_fname):
    base, hdr = read_safetensors_header(src_path)
    with open(src_path, "rb") as f:
        def load(name):
            m = hdr[name]
            f.seek(base + m["data_offsets"][0])
            return m["dtype"], m["shape"], f.read(m["data_offsets"][1] - m["data_offsets"][0])

        per_rank = [{} for _ in range(tp_size)]
        H = cfg["hidden_size"]
        inter_full = cfg["moe_intermediate_size"]
        inter_local = inter_full // tp_size
        n_q_local = cfg["num_attention_heads"] // tp_size
        n_og_local = cfg["o_groups"] // tp_size
        n_idx_local = cfg["index_n_heads"] // tp_size
        head_dim = cfg["head_dim"]
        o_lora = cfg["o_lora_rank"]
        idx_dim = cfg["index_head_dim"]

        # 1. Replicated small/norm/mHC/wq_a/wkv/compressor/gate/main_proj/markov_embed tensors
        for k in list(hdr.keys()):
            if ".experts." in k or ".shared_experts." in k:
                continue
            if any(k.endswith(s) for s in (
                ".attn.attn_sink", ".attn.wq_b.weight", ".attn.wq_b.scale",
                ".attn.wo_a.weight", ".attn.wo_a.scale", ".attn.wo_b.weight", ".attn.wo_b.scale",
                ".attn.indexer.wq_b.weight", ".attn.indexer.wq_b.scale", ".attn.indexer.weights_proj.weight",
                ".markov_head.head.weight",
            )):
                continue
            dt, sh, raw = load(k)
            for r in range(tp_size):
                per_rank[r][k] = (dt, sh, raw)

        # 2. Row/col-sharded attention & optional indexer & optional markov_head.head
        def put_row_shard(name, rows_per_rank):
            if name not in hdr:
                return
            dt, sh, raw = load(name)
            row_b = (len(raw) // sh[0])
            for r in range(tp_size):
                new_sh = [rows_per_rank] + sh[1:]
                per_rank[r][name] = (dt, new_sh, slice_rows_bytes(raw, row_b, r * rows_per_rank, rows_per_rank))

        def put_col_shard(name, cols_per_rank):
            if name not in hdr:
                return
            dt, sh, raw = load(name)
            es = dtype_itemsize(dt)
            full_rb = sh[1] * es
            c_rb = cols_per_rank * es
            for r in range(tp_size):
                per_rank[r][name] = (dt, [sh[0], cols_per_rank], slice_cols_bytes(raw, sh[0], full_rb, r * c_rb, c_rb))

        put_row_shard(f"{prefix}.attn.attn_sink", n_q_local)
        put_row_shard(f"{prefix}.attn.wq_b.weight", n_q_local * head_dim)
        put_row_shard(f"{prefix}.attn.wq_b.scale", (n_q_local * head_dim) // 32)
        put_row_shard(f"{prefix}.attn.wo_a.weight", n_og_local * o_lora)
        put_row_shard(f"{prefix}.attn.wo_a.scale", (n_og_local * o_lora) // 32)
        put_col_shard(f"{prefix}.attn.wo_b.weight", n_og_local * o_lora)
        put_col_shard(f"{prefix}.attn.wo_b.scale", (n_og_local * o_lora) // 32)
        put_row_shard(f"{prefix}.attn.indexer.wq_b.weight", n_idx_local * idx_dim)
        put_row_shard(f"{prefix}.attn.indexer.wq_b.scale", (n_idx_local * idx_dim) // 32)
        put_row_shard(f"{prefix}.attn.indexer.weights_proj.weight", n_idx_local)
        put_row_shard(f"{prefix}.markov_head.head.weight", cfg["vocab_size"] // tp_size)

        # 3. Shared experts (row-shard w1/w3, col-shard w2)
        put_row_shard(f"{prefix}.ffn.shared_experts.w1.weight", inter_local)
        put_row_shard(f"{prefix}.ffn.shared_experts.w1.scale", inter_local // 32)
        put_row_shard(f"{prefix}.ffn.shared_experts.w3.weight", inter_local)
        put_row_shard(f"{prefix}.ffn.shared_experts.w3.scale", inter_local // 32)
        put_col_shard(f"{prefix}.ffn.shared_experts.w2.weight", inter_local)
        put_col_shard(f"{prefix}.ffn.shared_experts.w2.scale", inter_local // 32)

        # 4. Pack all routed MXFP4 experts contiguously into 6 tensors per rank!
        w1_p = [bytearray(n_experts * inter_local * (H // 2)) for _ in range(tp_size)]
        s1_p = [bytearray(n_experts * inter_local * (H // 32)) for _ in range(tp_size)]
        w3_p = [bytearray(n_experts * inter_local * (H // 2)) for _ in range(tp_size)]
        s3_p = [bytearray(n_experts * inter_local * (H // 32)) for _ in range(tp_size)]
        w2_p = [bytearray(n_experts * H * (inter_local // 2)) for _ in range(tp_size)]
        s2_p = [bytearray(n_experts * H * (inter_local // 32)) for _ in range(tp_size)]

        w1_es, s1_es = inter_local * (H // 2), inter_local * (H // 32)
        w2_es, s2_es = H * (inter_local // 2), H * (inter_local // 32)
        for e in range(n_experts):
            ep = f"{prefix}.ffn.experts.{e}"
            _, _, bw1 = load(f"{ep}.w1.weight")
            _, _, bs1 = load(f"{ep}.w1.scale")
            _, _, bw3 = load(f"{ep}.w3.weight")
            _, _, bs3 = load(f"{ep}.w3.scale")
            _, _, bw2 = load(f"{ep}.w2.weight")
            _, _, bs2 = load(f"{ep}.w2.scale")
            for r in range(tp_size):
                w1_p[r][e * w1_es : (e + 1) * w1_es] = bw1[r * w1_es : (r + 1) * w1_es]
                s1_p[r][e * s1_es : (e + 1) * s1_es] = bs1[r * s1_es : (r + 1) * s1_es]
                w3_p[r][e * w1_es : (e + 1) * w1_es] = bw3[r * w1_es : (r + 1) * w1_es]
                s3_p[r][e * s1_es : (e + 1) * s1_es] = bs3[r * s1_es : (r + 1) * s1_es]
                w2_p[r][e * w2_es : (e + 1) * w2_es] = slice_cols_bytes(bw2, H, inter_full // 2, r * (inter_local // 2), inter_local // 2)
                s2_p[r][e * s2_es : (e + 1) * s2_es] = slice_cols_bytes(bs2, H, inter_full // 32, r * (inter_local // 32), inter_local // 32)

        pp = f"{prefix}.ffn.experts_packed"
        for r in range(tp_size):
            per_rank[r][f"{pp}.w1.weight"] = ("I8", [n_experts, inter_local, H // 2], w1_p[r])
            per_rank[r][f"{pp}.w1.scale"] = ("F8_E8M0", [n_experts, inter_local, H // 32], s1_p[r])
            per_rank[r][f"{pp}.w3.weight"] = ("I8", [n_experts, inter_local, H // 2], w3_p[r])
            per_rank[r][f"{pp}.w3.scale"] = ("F8_E8M0", [n_experts, inter_local, H // 32], s3_p[r])
            per_rank[r][f"{pp}.w2.weight"] = ("I8", [n_experts, H, inter_local // 2], w2_p[r])
            per_rank[r][f"{pp}.w2.scale"] = ("F8_E8M0", [n_experts, H, inter_local // 32], s2_p[r])
            out_path = os.path.join(out_dirs[r], shard_fname)
            write_safetensors(out_path, per_rank[r])
            for k in per_rank[r]:
                weight_maps[r][k] = shard_fname


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--layers", default="all", help="'all' or comma list e.g. '0,2'")
    args = ap.parse_args()

    t0 = time.time()
    with open(os.path.join(args.src_dir, "config.json")) as f:
        cfg = json.load(f)["text_config"]
    with open(os.path.join(args.src_dir, "model.safetensors.index.json")) as f:
        src_wm = json.load(f)["weight_map"]

    out_dirs = [os.path.join(args.out_root, f"r{r}") for r in range(args.tp)]
    weight_maps = [{} for _ in range(args.tp)]
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)
        for meta_fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "engram_token_map.json"):
            sp = os.path.join(args.src_dir, meta_fn)
            if os.path.exists(sp):
                shutil.copy2(sp, os.path.join(d, meta_fn))

    # Base tensors: embed, norm, sharded head
    embed_path = os.path.join(args.src_dir, src_wm["embed.weight"])
    head_path = os.path.join(args.src_dir, src_wm["head.weight"])
    ebase, ehdr = read_safetensors_header(embed_path)
    hbase, hhdr = read_safetensors_header(head_path)
    with open(embed_path, "rb") as fe, open(head_path, "rb") as fh:
        em = ehdr["embed.weight"]
        fe.seek(ebase + em["data_offsets"][0])
        emb_raw = fe.read(em["data_offsets"][1] - em["data_offsets"][0])
        nm = hhdr["norm.weight"]
        fh.seek(hbase + nm["data_offsets"][0])
        norm_raw = fh.read(nm["data_offsets"][1] - nm["data_offsets"][0])
        hm = hhdr["head.weight"]
        fh.seek(hbase + hm["data_offsets"][0])
        head_raw = fh.read(hm["data_offsets"][1] - hm["data_offsets"][0])
    v_loc = cfg["vocab_size"] // args.tp
    H = cfg["hidden_size"]
    for r in range(args.tp):
        base_t = {
            "embed.weight": (em["dtype"], em["shape"], emb_raw),
            "norm.weight": (nm["dtype"], nm["shape"], norm_raw),
            "head.weight": (hm["dtype"], [v_loc, H], slice_rows_bytes(head_raw, H * 2, r * v_loc, v_loc)),
        }
        write_safetensors(os.path.join(out_dirs[r], "base.safetensors"), base_t)
        for k in base_t:
            weight_maps[r][k] = "base.safetensors"
    print(f"[shard] wrote base.safetensors for {args.tp} ranks ({time.time() - t0:.1f}s)", flush=True)

    layer_list = list(range(cfg["num_hidden_layers"])) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    for lid in layer_list:
        src_fn = src_wm[f"layers.{lid}.attn_norm.weight"]
        shard_layer(
            os.path.join(args.src_dir, src_fn),
            f"layers.{lid}",
            cfg["n_routed_experts"],
            cfg,
            args.tp,
            out_dirs,
            weight_maps,
            f"layer_{lid:02d}.safetensors",
        )
        print(f"[shard] layer {lid:02d} done ({time.time() - t0:.1f}s)", flush=True)

    if args.layers == "all":
        for mid in range(cfg.get("num_nextn_predict_layers", 0)):
            src_fn = src_wm[f"mtp.{mid}.attn_norm.weight"]
            shard_layer(
                os.path.join(args.src_dir, src_fn),
                f"mtp.{mid}",
                cfg["dspark_n_routed_experts"],
                cfg,
                args.tp,
                out_dirs,
                weight_maps,
                f"mtp_{mid:02d}.safetensors",
            )
            print(f"[shard] mtp {mid:02d} done ({time.time() - t0:.1f}s)", flush=True)

    for r in range(args.tp):
        with open(os.path.join(out_dirs[r], "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"format": "fuego-ds1214-tp"}, "weight_map": weight_maps[r]}, f)
    print(f"[shard] ALL DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
