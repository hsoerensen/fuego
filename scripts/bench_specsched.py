#!/usr/bin/env python3
"""Live Multi-Agent Concurrency & SpecSched vs FIFO A/B benchmark against fuego OpenAI server."""
import argparse
import concurrent.futures
import json
import time
import urllib.request


def post_chat(url: str, prompt: str, max_tokens: int, priority: str = "normal", scheduler: str = "specsched", delay_s: float = 0.0):
    if delay_s > 0:
        time.sleep(delay_s)
    t0 = time.perf_counter()
    payload = {
        "model": "muse-glimmer-1.5-30b-nvfp4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "priority": priority,
        "scheduler": scheduler,
    }
    req = urllib.request.Request(
        f"{url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    tim = data.get("timings", {})
    toks = data.get("usage", {}).get("completion_tokens", tim.get("completion_tokens", 0))
    txt = data["choices"][0]["message"].get("content", "") or ""
    return {
        "wall_s": dt,
        "tokens": toks,
        "tok_s": toks / dt if dt > 0 else 0.0,
        "engine_tok_s": tim.get("tok_per_sec", 0.0),
        "prefill_ms": tim.get("prefill_ms", 0.0),
        "mode": tim.get("mode", ""),
        "priority": priority,
        "preview": txt[:50].replace("\n", " "),
    }


BG_PROMPTS = [
    "Write a detailed Python class implementing an AVL self-balancing binary search tree with insert, delete, rotations, and in-order traversal.",
    "Write a complete Python implementation of Dijkstra's shortest path algorithm using a min-heap with path reconstruction and unit tests.",
    "Write a thorough Python implementation of an LRU cache using a doubly linked list and hash map, including get, put, and eviction logic.",
    "Write a clean Python implementation of a Trie data structure with insert, search, starts_with, delete, and autocomplete suggestions.",
    "Write a complete Python implementation of merge sort and quicksort with benchmarks and stability explanation.",
    "Write a detailed Python implementation of a thread-safe bounded producer-consumer queue using Condition variables.",
    "Write a Python implementation of topological sort using Kahn's algorithm with cycle detection and example graph.",
]

CRIT_PROMPT = "Write a clean Python function `def is_prime(n: int) -> bool:` using 6k+-1 optimization, plus a helper `next_prime(n: int) -> int` with brief docstrings."


def run_ab_c4(url: str, scheduler: str, max_tokens: int):
    # The server serves higher priorities first in FIFO mode too, so the baseline sends equal ones.
    bg, crit = ("normal", "normal") if scheduler == "fifo" else ("low", "critical")
    t_all = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = []
        # 3 background tasks arrive at t=0
        for i in range(3):
            futs.append(("bg", ex.submit(post_chat, url, BG_PROMPTS[i], max_tokens, bg, scheduler, 0.0)))
        # 1 critical-path interactive agent arrives 0.15s later (while background jobs are already running!)
        futs.append(("crit", ex.submit(post_chat, url, CRIT_PROMPT, max_tokens, crit, scheduler, 0.15)))
        results = [(tag, f.result()) for tag, f in futs]
    wall_all = time.perf_counter() - t_all
    total_toks = sum(r["tokens"] for _, r in results)
    crit = [r for tag, r in results if tag == "crit"][0]
    bgs = [r for tag, r in results if tag == "bg"]
    agg_tps = total_toks / wall_all
    print(
        f"[C=4 {scheduler:9s}] wall={wall_all:5.2f}s | total={total_toks:4d} tok | AGG={agg_tps:6.2f} tok/s | "
        f"CRIT_LATENCY={crit['wall_s']:5.2f}s ({crit['tokens']} tok, {crit['tok_s']:.1f} tok/s) | "
        f"bg_avg={sum(b['wall_s'] for b in bgs)/len(bgs):.2f}s"
    )
    return {"wall": wall_all, "total_toks": total_toks, "agg_tps": agg_tps, "crit_s": crit["wall_s"], "crit_tps": crit["tok_s"]}


def run_c8(url: str, max_tokens: int):
    t_all = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = []
        for i in range(7):
            futs.append(("bg", ex.submit(post_chat, url, BG_PROMPTS[i], max_tokens, "normal", "specsched", 0.0)))
        futs.append(("crit", ex.submit(post_chat, url, CRIT_PROMPT, max_tokens, "critical", "specsched", 0.05)))
        results = [(tag, f.result()) for tag, f in futs]
    wall_all = time.perf_counter() - t_all
    total_toks = sum(r["tokens"] for _, r in results)
    crit = [r for tag, r in results if tag == "crit"][0]
    agg_tps = total_toks / wall_all
    print(
        f"[C=8 specsched] wall={wall_all:5.2f}s | total={total_toks:4d} tok | AGG={agg_tps:6.2f} tok/s | "
        f"CRIT_LATENCY={crit['wall_s']:5.2f}s ({crit['tokens']} tok, {crit['tok_s']:.1f} tok/s)"
    )
    return {"wall": wall_all, "total_toks": total_toks, "agg_tps": agg_tps, "crit_s": crit["wall_s"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--max-tokens", type=int, default=192)
    args = ap.parse_args()

    # Warmup / C=1 check
    r1 = post_chat(args.url, CRIT_PROMPT, args.max_tokens, "normal", "specsched", 0.0)
    print(f"[C=1 solo     ] wall={r1['wall_s']:5.2f}s | {r1['tokens']} tok | {r1['tok_s']:.2f} tok/s (engine={r1['engine_tok_s']:.2f}, mode={r1['mode']})")

    fifo = run_ab_c4(args.url, "fifo", args.max_tokens)
    spec = run_ab_c4(args.url, "specsched", args.max_tokens)
    speedup_crit = fifo["crit_s"] / spec["crit_s"] if spec["crit_s"] > 0 else 0.0
    print(
        f"==> C=4 SpecSched vs FIFO: Critical-path {fifo['crit_s']:.2f}s -> {spec['crit_s']:.2f}s "
        f"({speedup_crit:.2f}x faster!), Aggregate {fifo['agg_tps']:.1f} -> {spec['agg_tps']:.1f} tok/s"
    )
    run_c8(args.url, args.max_tokens)


if __name__ == "__main__":
    main()
