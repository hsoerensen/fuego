#!/usr/bin/env python3
"""Long-context (1K / 8K / 32K) SSE streaming speed & TTFT sweep for released Fuego Muse setups.

Measures identical single-user streaming requests (max_tokens=256, temperature=0.0, reasoning_effort="none")
at 1024, 8192, and 32768 input tokens (including chat template), separating fresh cold prompts from
prefix-cached follow-ups with 3 repetitions per size.
"""
import argparse
import json
import time
import urllib.request


BASE_PARA = (
    "Paragraph {i}: Distributed inference on unified-memory Blackwell nodes balances memory bandwidth, "
    "NVFP4 weight compression, sliding-window attention rings, and dual-rail RoCEv2 collectives so "
    "long-context coding assistants sustain predictable first-token latency and steady streaming decode "
    "across multi-thousand-token repositories without losing greedy determinism.\n"
)

TASK_SUFFIX = (
    "\nUsing only the architectural themes above, write a clean Python module with a class "
    "`ClusterMonitor` that tracks node latency, computes p50/p95/p99 summaries, and includes a short "
    "usage example."
)

FOLLOWUP_Q = (
    "Extend `ClusterMonitor` with a `to_markdown_table()` method that formats the latency summary "
    "and adds an alert column when p99 exceeds a configurable threshold."
)


def detect_model(url: str) -> str:
    with urllib.request.urlopen(f"{url.rstrip('/')}/v1/models", timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))["data"][0]["id"]


def sse_chat(url: str, model: str, messages, max_tokens: int = 256, reasoning_effort: str = "none", max_reasoning_tokens: int | None = None):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "reasoning_effort": reasoning_effort,
    }
    if max_reasoning_tokens is not None:
        body["max_reasoning_tokens"] = max_reasoning_tokens
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    text_parts = []
    usage = {}
    timings = {}
    finish_reason = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            ch = obj.get("choices") or []
            if ch:
                if ch[0].get("finish_reason"):
                    finish_reason = ch[0]["finish_reason"]
                delta = ch[0].get("delta") or {}
                if reasoning_effort == "none" and delta.get("reasoning_content"):
                    raise RuntimeError("Unexpected reasoning_content emitted while reasoning_effort='none'")
                content = delta.get("content") or ""
                if content:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    text_parts.append(content)
    t_end = time.perf_counter()
    if t_first is None:
        raise RuntimeError("No visible content tokens received in SSE stream")
    ttft_ms = (t_first - t0) * 1e3
    total_ms = (t_end - t0) * 1e3
    gen_s = max(t_end - t_first, 1e-6)
    if "completion_tokens" not in usage and "completion_tokens" not in timings:
        raise RuntimeError("Missing completion_tokens in both usage and timings")
    if "prompt_tokens" not in usage and "prompt_tokens" not in timings:
        raise RuntimeError("Missing prompt_tokens in both usage and timings")
    if "cached_prefix_tokens" not in timings:
        raise RuntimeError("Missing cached_prefix_tokens in timings")
    comp_toks = int(usage["completion_tokens"] if "completion_tokens" in usage else timings["completion_tokens"])
    prompt_toks = int(usage["prompt_tokens"] if "prompt_tokens" in usage else timings["prompt_tokens"])
    cached_toks = int(timings["cached_prefix_tokens"])
    ctd = usage.get("completion_tokens_details") or {}
    if isinstance(ctd, dict) and "reasoning_tokens" in ctd and ctd["reasoning_tokens"] is not None:
        reasoning_toks = int(ctd["reasoning_tokens"])
    elif "reasoning_tokens" in usage and usage["reasoning_tokens"] is not None:
        reasoning_toks = int(usage["reasoning_tokens"])
    else:
        reasoning_toks = None
    decode_tps = ((comp_toks - 1) / gen_s) if comp_toks > 1 else (comp_toks / max(total_ms * 1e-3, 1e-6))
    rec = {
        "prompt_tokens": prompt_toks,
        "cached_prefix_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_ms, 2),
        "decode_tps": round(decode_tps, 2),
        "total_ms": round(total_ms, 2),
        "finish_reason": finish_reason or "length",
        "mode": timings.get("mode", ""),
        "_text": "".join(text_parts),
    }
    if reasoning_toks is not None:
        rec["reasoning_tokens"] = reasoning_toks
    return rec


def build_prompt_for_target(url: str, model: str, target_tokens: int, tag: str) -> str:
    # Fast 2-step calibration using max_tokens=1 and reasoning_effort="none" so actual prompt_tokens lands within +/-20 tokens of target!
    n_paras = max(1, (target_tokens - 110) // 62)
    def make_txt(np_):
        body = "".join(BASE_PARA.format(i=k) for k in range(np_))
        return f"[{tag}]\n{body}{TASK_SUFFIX}"
    txt = make_txt(n_paras)
    probe = sse_chat(url, model, [{"role": "user", "content": txt}], max_tokens=1, reasoning_effort="none")
    pt = probe["prompt_tokens"]
    if pt > 0 and abs(pt - target_tokens) > 25:
        toks_per_para = max((pt - 110) / max(n_paras, 1), 20.0)
        n_paras = max(1, int(round((target_tokens - 110) / toks_per_para)))
        txt = make_txt(n_paras)
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--setup", required=True)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--engine-revision", required=True)
    ap.add_argument("--sizes", default="1024,8192,32768")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--max-reasoning-tokens", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = detect_model(args.url)
    # Warmup
    _ = sse_chat(args.url, model, [{"role": "user", "content": "Say ready in one word."}], max_tokens=8, reasoning_effort="none")

    sweep = {
        "setup": args.setup,
        "topology": args.topology,
        "model": model,
        "engine_revision": args.engine_revision,
        "output_budget": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "sizes": {},
    }

    for sz_str in [s.strip() for s in args.sizes.split(",") if s.strip()]:
        sz = int(sz_str)
        fresh_trials = []
        followup_trials = []
        # Calibrate paragraph count once per size
        cal_txt = build_prompt_for_target(args.url, model, sz, f"CAL_{sz}_{int(time.time())}")
        # Strip the calibration tag line so each trial gets its own unique cold prefix
        cal_body = cal_txt.split("\n", 1)[1]
        for rep in range(1, args.reps + 1):
            pid = f"ctx{sz}_fresh_r{rep}"
            cold_prompt = f"[FRESH_TRIAL_{args.setup}_{sz}_R{rep}_{int(time.time())}_{rep*137}]\n{cal_body}"
            # Reset prefix cache with a tiny 6-tok request before each fresh trial
            _ = sse_chat(args.url, model, [{"role": "user", "content": f"Reset {sz} {rep}."}], max_tokens=2, reasoning_effort="none")
            res = sse_chat(
                args.url,
                model,
                [{"role": "user", "content": cold_prompt}],
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                max_reasoning_tokens=args.max_reasoning_tokens,
            )
            assistant_txt = res.pop("_text", "")
            rec = {
                "prompt_id": pid,
                "prompt_tokens": res["prompt_tokens"],
                "cached_prefix_tokens": res["cached_prefix_tokens"],
                "completion_tokens": res["completion_tokens"],
                "ttft_ms": res["ttft_ms"],
                "decode_tps": res["decode_tps"],
                "total_ms": res["total_ms"],
                "finish_reason": res["finish_reason"],
            }
            if "reasoning_tokens" in res:
                rec["reasoning_tokens"] = res["reasoning_tokens"]
            fresh_trials.append(rec)
            print(
                f"[{args.setup} ctx={sz} fresh r{rep}] ptok={rec['prompt_tokens']} cached={rec['cached_prefix_tokens']} "
                f"ctok={rec['completion_tokens']} rtok={rec.get('reasoning_tokens')} TTFT={rec['ttft_ms']:.1f}ms decode={rec['decode_tps']:.2f} tok/s total={rec['total_ms']:.1f}ms",
                flush=True,
            )

            # Immediate follow-up reusing the exact same prefix!
            fpid = f"ctx{sz}_followup_r{rep}"
            fres = sse_chat(
                args.url,
                model,
                [
                    {"role": "user", "content": cold_prompt},
                    {"role": "assistant", "content": assistant_txt},
                    {"role": "user", "content": FOLLOWUP_Q},
                ],
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                max_reasoning_tokens=args.max_reasoning_tokens,
            )
            fres.pop("_text", None)
            frec = {
                "prompt_id": fpid,
                "prompt_tokens": fres["prompt_tokens"],
                "cached_prefix_tokens": fres["cached_prefix_tokens"],
                "completion_tokens": fres["completion_tokens"],
                "ttft_ms": fres["ttft_ms"],
                "decode_tps": fres["decode_tps"],
                "total_ms": fres["total_ms"],
                "finish_reason": fres["finish_reason"],
            }
            if "reasoning_tokens" in fres:
                frec["reasoning_tokens"] = fres["reasoning_tokens"]
            followup_trials.append(frec)
            print(
                f"[{args.setup} ctx={sz} fup   r{rep}] ptok={frec['prompt_tokens']} cached={frec['cached_prefix_tokens']} "
                f"ctok={frec['completion_tokens']} rtok={frec.get('reasoning_tokens')} TTFT={frec['ttft_ms']:.1f}ms decode={frec['decode_tps']:.2f} tok/s total={frec['total_ms']:.1f}ms",
                flush=True,
            )

        sweep["sizes"][str(sz)] = {"fresh": fresh_trials, "followup": followup_trials}

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sweep, f, indent=2)
        f.write("\n")
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
