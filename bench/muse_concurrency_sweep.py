#!/usr/bin/env python3
"""Adaptive peak-finding multi-user concurrency sweep for released Fuego Muse setups.

Starts at level 1 (anchored to validated context_sweep fresh trials), then doubles
(2, 4, 8, 16, ...) measuring 3 full repeats per level (unique fresh prompts calibrated
within +/-32 tokens of target input length, cached_prefix_tokens in {0, 68}, 256 visible
output tokens per user, temperature=0.0, reasoning_effort="none").

Adaptive peak-finding rule:
- Score at each level c = unrounded median across 3 repeats of (1000.0 * sum(completion_tokens) / wall_ms).
- Ties break strictly toward smaller c: rank key = (unrounded_median_tps, -c).
- Double c while throughput strictly improves (or wins rank key) up to max_safe_concurrency.
- On the first drop below best observed throughput, run a fresh 3-repeat confirmation recheck
  (distinct prompt_ids; initial 3 repeats preserved in recheck_initial_repeats, confirmed 3 in repeats).
- Only reproducible explicit server capacity rejections (HTTP 429/503/capacity error confirmed across
  two independent attempts) record {"status": "capacity_exceeded", "reason": "server_capacity", "confirmed": true}.
  All other errors (wrong token counts, bad cache state, network/missing fields) abort the run.
- Once decline or capacity_exceeded is confirmed, refine intermediate midpoints around best_c and
  recompute peak_concurrency across all status=="ok" levels by (unrounded_median_tps, -c).
"""
import argparse
import json
import statistics
import threading
import time
import urllib.error

from muse_context_sweep import build_prompt_for_target, detect_model, sse_chat


def unrounded_median_total_tps(repeats) -> float:
    vals = []
    for rep in repeats:
        tot_toks = sum(r["completion_tokens"] for r in rep["requests"])
        vals.append(1000.0 * tot_toks / rep["wall_ms"])
    return float(statistics.median(vals))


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

    # Barrier action stamps t_wall0 BEFORE releasing any worker so total_ms <= wall_ms always holds!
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
            # Confirm reproducible explicit server capacity rejection on a second independent attempt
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


def rank_key(tps: float, c: int) -> tuple[float, int]:
    return (tps, -c)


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
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = detect_model(args.url)
    _ = sse_chat(args.url, model, [{"role": "user", "content": "Say ready in one word."}], max_tokens=8)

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

        tested = {1: ({"status": "ok", "source": "context_sweep_anchor"}, l1_tps)}
        best_c = 1
        best_tps = l1_tps
        stop_reason = "safety_limit"
        stop_c = None

        # Phase 1: Exponential doubling (2, 4, 8, 16, ...)
        c = 2
        while c <= args.max_safe_concurrency:
            entry, tps = measure_level(args.url, model, args.setup, sz, cal_body, c, 1, args.reps, args.max_tokens)
            if entry["status"] != "ok":
                tested[c] = (entry, 0.0)
                stop_reason = "capacity_exceeded"
                stop_c = c
                break
            if rank_key(tps, c) <= rank_key(best_tps, best_c):
                print(f"[{args.setup} ctx={sz} c={c}] Drop/tie ({tps:.4f} vs best {best_tps:.4f} @ c={best_c}), confirming...", flush=True)
                entry2, tps2 = measure_level(args.url, model, args.setup, sz, cal_body, c, 2, args.reps, args.max_tokens)
                if entry2["status"] != "ok":
                    tested[c] = (entry2, 0.0)
                    stop_reason = "capacity_exceeded"
                    stop_c = c
                    break
                entry2["rechecked"] = True
                entry2["recheck_initial_repeats"] = entry["repeats"]
                tested[c] = (entry2, tps2)
                if rank_key(tps2, c) > rank_key(best_tps, best_c):
                    best_c, best_tps = c, tps2
                    c *= 2
                    continue
                stop_reason = "decline"
                stop_c = c
                break
            tested[c] = (entry, tps)
            best_c, best_tps = c, tps
            c *= 2

        # Phase 2: Midpoint bracket refinement around best_c
        sorted_ok = sorted(k for k, (e, _) in tested.items() if e["status"] == "ok")
        candidates = []
        idx = sorted_ok.index(best_c)
        if idx > 0:
            lo = sorted_ok[idx - 1]
            if best_c - lo >= 2:
                candidates.append((lo + best_c) // 2)
        hi = stop_c if stop_c is not None else (sorted_ok[idx + 1] if idx + 1 < len(sorted_ok) else None)
        if hi is not None and hi - best_c >= 2:
            mid = (best_c + hi) // 2
            candidates.append(mid)
            if hi - best_c >= 4:
                q1 = best_c + (hi - best_c) // 4
                if q1 != mid and q1 not in candidates:
                    candidates.append(q1)

        for cand in sorted(set(candidates)):
            if cand in tested or cand > args.max_safe_concurrency:
                continue
            print(f"[{args.setup} ctx={sz}] Bracket refinement at c={cand}...", flush=True)
            entry, tps = measure_level(args.url, model, args.setup, sz, cal_body, cand, 1, args.reps, args.max_tokens)
            tested[cand] = (entry, tps)

        # Recompute peak_concurrency strictly across all status=="ok" levels by unrounded (rate, -c)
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
