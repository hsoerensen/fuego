#!/usr/bin/env python3
import json
import time
import urllib.request

URL = "http://127.0.0.1:8080/v1/chat/completions"

def post(payload):
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())

print("=== 1. SSE STREAMING TEST ===")
t0 = time.time()
req = urllib.request.Request(
    URL,
    data=json.dumps({
        "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas."}],
        "max_tokens": 48,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "stream": True,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
chunks, text_acc, got_done = 0, [], False
first_chunk_ms = None
with urllib.request.urlopen(req, timeout=60) as r:
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            got_done = True
            break
        obj = json.loads(data)
        d = obj["choices"][0]["delta"].get("content", "")
        if d:
            if first_chunk_ms is None:
                first_chunk_ms = (time.time() - t0) * 1000.0
            chunks += 1
            text_acc.append(d)
joined = "".join(text_acc)
print(f"SSE: chunks={chunks}, got_done={got_done}, first_chunk={first_chunk_ms:.1f}ms, text={joined!r}")
assert chunks >= 5 and got_done

print("\n=== 2. MULTI-TURN PREFIX KV CACHE REUSE TEST ===")
sys_long = "You are a helpful systems architect. " + " ".join(
    [f"Rule {i}: Always keep latency low and verify hardware metrics." for i in range(1, 22)]
)
m1 = [
    {"role": "system", "content": sys_long},
    {"role": "user", "content": "What is our main latency rule? Answer in 1 short sentence."},
]
r1 = post({"messages": m1, "max_tokens": 40, "temperature": 0.0, "reasoning_effort": "none"})
a1 = r1["choices"][0]["message"]["content"]
t1 = r1["timings"]
print(f"Turn 1: prompt_tok={t1['prompt_tokens']}, cached_prefix={t1['cached_prefix_tokens']}, prefill_ms={t1['prefill_ms']:.2f}ms | ans={a1[:80]!r}")

m2 = m1 + [
    {"role": "assistant", "content": a1},
    {"role": "user", "content": "And what should we always verify? Answer in 1 short sentence."},
]
r2 = post({"messages": m2, "max_tokens": 40, "temperature": 0.0, "reasoning_effort": "none"})
a2 = r2["choices"][0]["message"]["content"]
t2 = r2["timings"]
speedup = t1["prefill_ms"] / t2["prefill_ms"]
print(f"Turn 2: prompt_tok={t2['prompt_tokens']}, cached_prefix={t2['cached_prefix_tokens']}, prefill_ms={t2['prefill_ms']:.2f}ms | TTFT_speedup={speedup:.2f}x | ans={a2[:80]!r}")
assert t2["cached_prefix_tokens"] > 200 and t2["prefill_ms"] < t1["prefill_ms"] * 0.5

print("\n=== 3. OPENAI TOOL CALLING TEST ===")
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}]
rt = post({
    "messages": [{"role": "user", "content": "What is the weather in San Juan right now?"}],
    "tools": tools,
    "max_tokens": 96,
    "temperature": 0.0,
    "reasoning_effort": "none",
})
ch = rt["choices"][0]
print("Tool call finish_reason:", ch["finish_reason"], "| message:", json.dumps(ch["message"]))
assert ch["finish_reason"] == "tool_calls" and ch["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
print("\nALL 3 GOAL #4 PRODUCTION SERVER TESTS PASSED!")
