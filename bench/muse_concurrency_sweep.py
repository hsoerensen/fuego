#!/usr/bin/env python3
"""Adaptive peak-finding multi-user concurrency sweep for released Fuego Muse setups.

Starts at level 1 (anchored to validated context_sweep fresh trials), then doubles
(2, 4, 8, 16, ...) measuring 3 full repeats per level (unique fresh prompts calibrated
within +/-32 tokens of target input length, 256 visible output tokens per user,
temperature=0.0, reasoning_effort="none").

Adaptive peak-finding rule:
- Score at each level c = median across 3 repeats of (sum(completion_tokens) / (wall_ms / 1000.0)).
- Double c while throughput improves (or stays within noise) up to max_safe_concurrency.
- On the first drop below best observed throughput, recheck c with a fresh 3-repeat confirmation
  pass (keeping the full confirmed measurements) to rule out transient noise.
- Once a decline (or capacity_exceeded) is confirmed at c_hi above best_c, refine intermediate
  counts around best_c (midpoints in [prev_c, best_c] and [best_c, c_hi]) to locate the peak.
- Retain every tested level including the decline; omit unattempted higher levels after a hard
  capacity_exceeded or safety_limit stop.
"""
import argparse
import json
import statistics
import threading
import time

from muse_context_sweep import build_prompt_for_target, detect_model, sse_chat


def median_total_tps(repeats) -> float:
    vals = []
    for rep in repeats:
        tot_toks = sum(r["completion_tokens"] for r in rep["requests"] if r["ok"])
        vals.append(tot_toks / max(rep["wall_ms"] / 1000.0, 1e-6))
    return round(float(statistics.median(vals)), 2) if vals else 0.0


def run_level_repeat(url: str, model: str, setup: str, sz: int, cal_body: str, c: int, rep: int, max_tokens: int):
    _ = sse_chat(url, model, [{"role": "user", "content": f"Reset conc {sz} c{c} r{rep}."}], max_tokens=2)

    barrier = threading.Barrier(c)
    results = [None] * c
    errors = []
    ts_base = int(time.time())

    def worker(slot: int):
        pid = f"ctx{sz}_c{c}_r{rep}_s{slot}"
        prompt = f"[CONC_{setup}_{sz}_C{c}_R{rep}_S{slot}_{ts_base + slot}]\n{cal_body}"
        try:
            barrier.wait(timeout=30)
            res = sse_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=max_tokens)
            res.pop("_text", None)
            ok = (
                res["completion_tokens"] == max_tokens
                and abs(res["prompt_tokens"] - sz) <= 32
                and res["cached_prefix_tokens"] <= 68
                and res["ttft_ms"] > 0
                and res["decode_tps"] > 0
                and res["total_ms"] > 0
            )
            results[slot] = {
                "slot": slot,
                "prompt_id": pid,
                "prompt_tokens": res["prompt_tokens"],
                "cached_prefix_tokens": res["cached_prefix_tokens"],
                "completion_tokens": res["completion_tokens"],
                "ttft_ms": res["ttft_ms"],
                "decode_tps": res["decode_tps"],
                "total_ms": res["total_ms"],
                "ok": ok,
            }
            if not ok:
                errors.append(
                    f"slot {slot}: ptok={res['prompt_tokens']} cached={res['cached_prefix_tokens']} ctok={res['completion_tokens']}"
                )
        except Exception as exc:
            errors.append(f"slot {slot}: {type(exc).__name__}: {exc}")
            results[slot] = {
                "slot": slot,
                "prompt_id": pid,
                "prompt_tokens": 0,
                "cached_prefix_tokens": 0,
                "completion_tokens": 0,
                "ttft_ms": 0.0,
                "decode_tps": 0.0,
                "total_ms": 0.0,
                "ok": False,
            }

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(c)]
    t_wall0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall_ms = round((time.perf_counter() - t_wall0) * 1e3, 2)
    return {"repeat": rep, "wall_ms": wall_ms, "requests": results}, errors


def measure_level(url: str, model: str, setup: str, sz: int, cal_body: str, c: int, reps: int, max_tokens: int):
    repeats = []
    errs_all = []
    for rep in range(1, reps + 1):
        rep_rec, errs = run_level_repeat(url, model, setup, sz, cal_body, c, rep, max_tokens)
        repeats.append(rep_rec)
        errs_all.extend(errs)
        ok_reqs = [r for r in rep_rec["requests"] if r["ok"]]
        tot_tps = sum(r["completion_tokens"] for r in ok_reqs) / max(rep_rec["wall_ms"] / 1000.0, 1e-6)
        mean_tot = sum(r["total_ms"] for r in ok_reqs) / max(len(ok_reqs), 1)
        print(
            f"[{setup} ctx={sz} c={c:2d} r{rep}] ok={len(ok_reqs)}/{c} wall={rep_rec['wall_ms']:.1f}ms "
            f"total_tps={tot_tps:.2f} mean_total={mean_tot:.1f}ms",
            flush=True,
        )
    if errs_all:
        return {"status": "capacity_exceeded", "reason": "; ".join(errs_all[:5])}, 0.0
    med = median_total_tps(repeats)
    return {"status": "ok", "repeats": repeats}, med


def load_level1_tps(speed_json_path: str, sz_str: str) -> float:
    with open(speed_json_path, encoding="utf-8") as f:
        sp = json.load(f)
    cs = sp["context_sweep"]
    sz_map = cs.get("sizes") if isinstance(cs.get("sizes"), dict) else cs
    fresh = sz_map[sz_str]["fresh"]
    vals = [tr["completion_tokens"] / max(tr["total_ms"] / 1000.0, 1e-6) for tr in fresh]
    return round(float(statistics.median(vals)), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--setup", required=True)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--engine-revision", required=True)
    ap.add_argument("--anchor-speed-json", required=True, help="Validated speed.json containing context_sweep level-1 anchor")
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
        cal_txt = build_prompt_for_target(args.url, model, sz, f"CONC_CAL_{sz}_{int(time.time())}")
        cal_body = cal_txt.split("\n", 1)[1]

        l1_tps = load_level1_tps(args.anchor_speed_json, sz_str)
        print(f"[{args.setup} ctx={sz}] Level 1 anchor median total_tps={l1_tps:.2f}", flush=True)

        tested = {1: ({"status": "ok", "source": "context_sweep_anchor"}, l1_tps)}
        best_c = 1
        best_tps = l1_tps
        stop_reason = "safety_limit"
        stop_c = None

        # Phase 1: Exponential doubling (2, 4, 8, 16, ...)
        c = 2
        while c <= args.max_safe_concurrency:
            entry, tps = measure_level(args.url, model, args.setup, sz, cal_body, c, args.reps, args.max_tokens)
            if entry["status"] != "ok":
                tested[c] = (entry, 0.0)
                stop_reason = "capacity_exceeded"
                stop_c = c
                break
            if tps < best_tps:
                # Confirm decline with a fresh 3-repeat pass to rule out transient noise;
                # keep exactly 3 repeats in `repeats` and preserve the initial pass in `recheck_initial_repeats`.
                print(f"[{args.setup} ctx={sz} c={c}] Drop ({tps:.2f} < {best_tps:.2f}), rechecking...", flush=True)
                entry2, tps2 = measure_level(args.url, model, args.setup, sz, cal_body, c, args.reps, args.max_tokens)
                if entry2["status"] != "ok":
                    tested[c] = (entry2, 0.0)
                    stop_reason = "capacity_exceeded"
                    stop_c = c
                    break
                entry2["rechecked"] = True
                entry2["recheck_initial_repeats"] = entry["repeats"]
                if tps2 >= best_tps:
                    tested[c] = (entry2, tps2)
                    best_c, best_tps = c, tps2
                    c *= 2
                    continue
                # Decline confirmed: keep confirmed 3-repeat pass
                tested[c] = (entry2, tps2)
                stop_reason = "decline"
                stop_c = c
                break
            tested[c] = (entry, tps)
            best_c, best_tps = c, tps
            c *= 2

        # Phase 2: Bracket refinement around best_c to locate true peak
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
            entry, tps = measure_level(args.url, model, args.setup, sz, cal_body, cand, args.reps, args.max_tokens)
            tested[cand] = (entry, tps)
            if entry["status"] == "ok" and tps > best_tps:
                best_c, best_tps = cand, tps

        levels_out = {str(k): tested[k][0] for k in sorted(tested)}
        out["sizes"][sz_str] = {
            "stop_reason": stop_reason,
            "peak_concurrency": best_c,
            "peak_confirmed": stop_reason in ("decline", "capacity_exceeded"),
            "levels": levels_out,
        }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
