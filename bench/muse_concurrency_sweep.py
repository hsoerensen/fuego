#!/usr/bin/env python3
"""Adaptive peak-finding multi-user concurrency sweep for released Fuego Muse setups.

Canonical rule (aligned with bench/TESTING_PROTOCOL.md and enfuego.dev):
- Starts at level 1 (anchored to validated context_sweep fresh trials).
- Minimum doubling sweep: 1, 2, 4, 8 (stopping earlier ONLY on confirmed server_capacity).
- At c=2 and c=4, recheck any dip/tie against running best (retaining both passes, using
  final pass) and ALWAYS continue doubling.
- At c >= 8, a confirmed dip or tie against running best stops doubling (stop_reason="decline").
- Confirmed reproducible server capacity rejection (two independent attempts) stops immediately
  with {"status": "capacity_exceeded", "reason": "server_capacity", "confirmed": true}.
- Midpoint refinement: refine midpoints between best doubling and its nearest tested neighbors
  on each side (including a rejected upper boundary), then rank all status=="ok" levels by
  unrounded (median_total_tps, -c).
- Supports --checkpoint JSON file so multi-window runs resume cleanly without losing completed levels.
"""
import argparse
import json
import os
import statistics
import threading
import time
import urllib.error
from pathlib import Path

from muse_context_sweep import build_prompt_for_target, detect_model, sse_chat


def unrounded_median_total_tps(repeats) -> float:
    vals = []
    for rep in repeats:
        tot_toks = sum(r["completion_tokens"] for r in rep["requests"])
        vals.append(1000.0 * tot_toks / rep["wall_ms"])
    return float(statistics.median(vals))


def rank_key(tps: float, c: int) -> tuple[float, int]:
    return (tps, -c)


def is_server_capacity_http_error(exc: Exception) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code in (429, 507):
            return True
        if exc.code == 503:
            try:
                body = exc.read().decode("utf-8", errors="ignore").lower()
                if any(k in body for k in ("capacity", "out of memory", "queue full", "slots exhausted", "too many requests", "kv cache full", "server overloaded")):
                    return True
            except Exception:
                pass
    return False


def run_level_repeat(url: str, model: str, setup: str, sz: int, cal_body: str, c: int, pass_idx: int, rep: int, max_tokens: int):
    _ = sse_chat(url, model, [{"role": "user", "content": f"Reset conc {sz} c{c} p{pass_idx} r{rep}."}], max_tokens=2)

    wall_start = [0.0]

    def mark_release():
        wall_start[0] = time.perf_counter()

    barrier = threading.Barrier(c + 1, action=mark_release)
    results = [None] * c
    capacity_hits = []
    fatal_errors = []
    ts_base = int(time.time())

    def worker(slot: int):
        pid = f"ctx{sz}_c{c}_p{pass_idx}_r{rep}_s{slot}"
        prompt = f"[CONC_{setup}_{sz}_C{c}_P{pass_idx}_R{rep}_S{slot}_{ts_base + slot}]\n{cal_body}"
        try:
            barrier.wait(timeout=30)
            res = sse_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=max_tokens)
            res.pop("_text", None)
            if res["completion_tokens"] != max_tokens:
                fatal_errors.append(f"slot {slot}: completion_tokens={res['completion_tokens']} != {max_tokens}")
                return
            if abs(res["prompt_tokens"] - sz) > 32:
                fatal_errors.append(f"slot {slot}: prompt_tokens={res['prompt_tokens']} outside {sz}+/-32")
                return
            if res["cached_prefix_tokens"] not in (0, 68):
                fatal_errors.append(f"slot {slot}: cached_prefix_tokens={res['cached_prefix_tokens']} not in {{0, 68}}")
                return
            if res["ttft_ms"] <= 0 or res["decode_tps"] <= 0 or res["total_ms"] <= 0:
                fatal_errors.append(f"slot {slot}: non-positive timing")
                return
            results[slot] = {
                "slot": slot,
                "prompt_id": pid,
                "prompt_tokens": res["prompt_tokens"],
                "cached_prefix_tokens": res["cached_prefix_tokens"],
                "completion_tokens": res["completion_tokens"],
                "ttft_ms": res["ttft_ms"],
                "decode_tps": res["decode_tps"],
                "total_ms": res["total_ms"],
                "ok": True,
            }
        except Exception as exc:
            if is_server_capacity_http_error(exc):
                capacity_hits.append(f"slot {slot}: HTTP {getattr(exc, 'code', '?')}")
            else:
                fatal_errors.append(f"slot {slot}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(c)]
    for t in threads:
        t.start()
    barrier.wait(timeout=30)
    for t in threads:
        t.join()
    wall_ms = round((time.perf_counter() - wall_start[0]) * 1e3, 2)

    if fatal_errors:
        raise RuntimeError(f"Invalid sweep run at ctx={sz} c={c} p{pass_idx} r{rep}: {'; '.join(fatal_errors[:3])}")
    if capacity_hits:
        return None, True
    return {"repeat": rep, "wall_ms": wall_ms, "requests": results}, False


def measure_level(url: str, model: str, setup: str, sz: int, cal_body: str, c: int, pass_idx: int, reps: int, max_tokens: int):
    repeats = []
    for rep in range(1, reps + 1):
        rep_rec, cap_hit = run_level_repeat(url, model, setup, sz, cal_body, c, pass_idx, rep, max_tokens)
        if cap_hit:
            print(f"[{setup} ctx={sz} c={c:2d}] Server capacity rejection observed; confirming with second independent attempt...", flush=True)
            _, cap_hit2 = run_level_repeat(url, model, setup, sz, cal_body, c, pass_idx + 100, 1, max_tokens)
            if not cap_hit2:
                raise RuntimeError(f"Non-reproducible capacity error at ctx={sz} c={c}; aborting run")
            return {"status": "capacity_exceeded", "reason": "server_capacity", "confirmed": True}, 0.0
        repeats.append(rep_rec)
        tot_toks = sum(r["completion_tokens"] for r in rep_rec["requests"])
        tot_tps = 1000.0 * tot_toks / rep_rec["wall_ms"]
        mean_tot = sum(r["total_ms"] for r in rep_rec["requests"]) / c
        print(
            f"[{setup} ctx={sz} c={c:2d} p{pass_idx} r{rep}] ok={c}/{c} wall={rep_rec['wall_ms']:.1f}ms "
            f"total_tps={tot_tps:.2f} mean_total={mean_tot:.1f}ms",
            flush=True,
        )
    med = unrounded_median_total_tps(repeats)
    return {"status": "ok", "repeats": repeats}, med


def load_level1_anchor_tps(speed_json_path: str, expected_setup: str, expected_model: str, expected_topo: str, expected_rev: str, sz_str: str) -> float:
    with open(speed_json_path, encoding="utf-8") as f:
        sp = json.load(f)
    if sp.get("model") != expected_model:
        raise RuntimeError(f"Anchor speed.json model mismatch: {sp.get('model')} != {expected_model}")
    if sp.get("topology") != expected_topo:
        raise RuntimeError(f"Anchor speed.json topology mismatch: {sp.get('topology')} != {expected_topo}")
    cs = sp.get("context_sweep") or {}
    if cs.get("setup") != expected_setup or cs.get("topology") != expected_topo or cs.get("engine_revision") != expected_rev:
        raise RuntimeError(
            f"Anchor context_sweep metadata mismatch: setup={cs.get('setup')}, topo={cs.get('topology')}, rev={cs.get('engine_revision')}"
        )
    if "model" in cs and cs["model"] != expected_model:
        raise RuntimeError(f"Anchor context_sweep model mismatch: {cs['model']} != {expected_model}")
    sz_map = cs.get("sizes") if isinstance(cs.get("sizes"), dict) else cs
    fresh = sz_map[sz_str]["fresh"]
    if len(fresh) != 3:
        raise RuntimeError(f"Anchor context_sweep.{sz_str}.fresh expected 3 trials, got {len(fresh)}")
    vals = [1000.0 * tr["completion_tokens"] / tr["total_ms"] for tr in fresh]
    return float(statistics.median(vals))


def load_checkpoint(path: Path | None) -> dict:
    if path and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_checkpoint(path: Path | None, ckpt: dict):
    if not path:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ckpt, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--setup", required=True)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--engine-revision", required=True)
    ap.add_argument("--anchor-speed-json", required=True)
    ap.add_argument("--sizes", default="8192")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-seq", type=int, default=36864)
    ap.add_argument("--max-concurrent-slots", type=int, default=8)
    ap.add_argument("--max-safe-concurrency", type=int, default=32)
    ap.add_argument("--checkpoint", default=None, help="Optional checkpoint JSON to resume completed levels across short windows")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = detect_model(args.url)
    _ = sse_chat(args.url, model, [{"role": "user", "content": "Say ready in one word."}], max_tokens=8)

    ckpt_path = Path(args.checkpoint) if args.checkpoint else None
    ckpt = load_checkpoint(ckpt_path)

    out = {
        "version": 1,
        "setup": args.setup,
        "model": model,
        "topology": args.topology,
        "engine_revision": args.engine_revision,
        "output_budget": args.max_tokens,
        "reasoning_effort": "none",
        "max_seq": args.max_seq,
        "max_concurrent_slots": args.max_concurrent_slots,
        "sizes": {},
    }

    for sz_str in [s.strip() for s in args.sizes.split(",") if s.strip()]:
        sz = int(sz_str)
        l1_tps = load_level1_anchor_tps(args.anchor_speed_json, args.setup, model, args.topology, args.engine_revision, sz_str)
        print(f"[{args.setup} ctx={sz}] Verified Level 1 anchor unrounded median total_tps={l1_tps:.4f}", flush=True)

        cal_txt = build_prompt_for_target(args.url, model, sz, f"CONC_CAL_{sz}_{int(time.time())}")
        cal_body = cal_txt.split("\n", 1)[1]

        sz_ckpt = ckpt.setdefault(sz_str, {})
        tested: dict[int, tuple[dict, float]] = {1: ({"status": "ok", "source": "context_sweep_anchor"}, l1_tps)}
        for k_str, entry in sz_ckpt.items():
            ck = int(k_str)
            tps_val = unrounded_median_total_tps(entry["repeats"]) if entry.get("status") == "ok" and "repeats" in entry else 0.0
            tested[ck] = (entry, tps_val)

        best_dbl_c = 1
        best_dbl_tps = l1_tps
        stop_reason = "safety_limit"
        doublings_tested = [1]

        # Phase 1: Exponential doubling (minimum 1, 2, 4, 8 unless confirmed server_capacity)
        c = 2
        while c <= args.max_safe_concurrency:
            if c in tested:
                entry, tps = tested[c]
                print(f"[{args.setup} ctx={sz} c={c}] Resumed from checkpoint (status={entry['status']} tps={tps:.4f})", flush=True)
            else:
                entry, tps = measure_level(args.url, model, args.setup, sz, cal_body, c, 1, args.reps, args.max_tokens)
                if entry["status"] == "ok" and rank_key(tps, c) <= rank_key(best_dbl_tps, best_dbl_c):
                    print(f"[{args.setup} ctx={sz} c={c}] Dip/tie ({tps:.4f} vs best {best_dbl_tps:.4f} @ c={best_dbl_c}), confirming...", flush=True)
                    entry2, tps2 = measure_level(args.url, model, args.setup, sz, cal_body, c, 2, args.reps, args.max_tokens)
                    if entry2["status"] != "ok":
                        entry, tps = entry2, 0.0
                    else:
                        entry2["rechecked"] = True
                        entry2["recheck_initial_repeats"] = entry["repeats"]
                        entry, tps = entry2, tps2
                tested[c] = (entry, tps)
                sz_ckpt[str(c)] = entry
                save_checkpoint(ckpt_path, ckpt)

            doublings_tested.append(c)
            if entry["status"] != "ok":
                stop_reason = "capacity_exceeded"
                break
            if rank_key(tps, c) > rank_key(best_dbl_tps, best_dbl_c):
                best_dbl_c, best_dbl_tps = c, tps
            elif c >= 8:
                # Confirmed dip/tie at c >= 8 stops doubling; at c=2 and c=4 always continue through 8!
                stop_reason = "decline"
                break
            c *= 2

        # Phase 2: Refine midpoints between best_dbl_c and its nearest tested doubling neighbors on each side
        # (including a rejected/declined upper boundary)
        doublings_sorted = sorted(doublings_tested)
        idx = doublings_sorted.index(best_dbl_c)
        candidates = []
        if idx > 0:
            lo = doublings_sorted[idx - 1]
            if best_dbl_c - lo >= 2:
                candidates.append((lo + best_dbl_c) // 2)
        if idx + 1 < len(doublings_sorted):
            hi = doublings_sorted[idx + 1]
            if hi - best_dbl_c >= 2:
                candidates.append((best_dbl_c + hi) // 2)

        for cand in sorted(set(candidates)):
            if cand > args.max_safe_concurrency:
                continue
            if cand in tested:
                print(f"[{args.setup} ctx={sz} c={cand}] Refinement resumed from checkpoint", flush=True)
                continue
            print(f"[{args.setup} ctx={sz}] Midpoint refinement at c={cand}...", flush=True)
            entry, tps = measure_level(args.url, model, args.setup, sz, cal_body, cand, 1, args.reps, args.max_tokens)
            tested[cand] = (entry, tps)
            sz_ckpt[str(cand)] = entry
            save_checkpoint(ckpt_path, ckpt)

        # Rank all status=="ok" tested levels by unrounded (rate, -c)
        ok_items = [(k, tps) for k, (e, tps) in tested.items() if e["status"] == "ok"]
        peak_c, _ = max(ok_items, key=lambda kv: rank_key(kv[1], kv[0]))

        levels_out = {str(k): tested[k][0] for k in sorted(tested)}
        out["sizes"][sz_str] = {
            "stop_reason": stop_reason,
            "peak_concurrency": peak_c,
            "peak_confirmed": stop_reason in ("decline", "capacity_exceeded"),
            "levels": levels_out,
        }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
