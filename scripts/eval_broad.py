#!/usr/bin/env python3
"""Broad quality evaluator for Fuego OpenAI-compatible HTTP servers (zero external deps).

Supports deterministic subsets of:
  - GPQA Diamond (gpqa_diamond_mc.jsonl)
  - MMLU-Pro (mmlu_pro_test60.jsonl)
  - IFEval (ifeval_60.jsonl)
"""
import argparse
import base64
import json
import pickle
import re
import subprocess
import sys
import urllib.request
import zlib


def detect_model(base_url: str) -> str:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models")
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode("utf-8"))
        return data["data"][0]["id"]


def post_chat(base_url: str, model: str, messages, max_tokens: int = 512,
              temperature: float = 0.0, use_spec: bool = True, reasoning_effort: str = "none"):
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "use_spec": use_spec,
        "reasoning_effort": reasoning_effort,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))


def extract_choice(text: str, valid_letters: str) -> str:
    pat_box = rf"\\boxed\{{\s*\(?([{valid_letters}])\)?\s*\}}"
    m = re.findall(pat_box, text)
    if m:
        return m[-1]
    pat_ans = rf"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([{valid_letters}])\)?\b"
    m = re.findall(pat_ans, text, re.I)
    if m:
        return m[-1].upper()
    m = re.findall(rf"\b([{valid_letters}])\b", text)
    return m[-1] if m else ""


def check_relation(count: int, target: int, relation: str) -> bool:
    if relation == "at least":
        return count >= target
    if relation == "less than":
        return count < target
    if relation == "at most":
        return count <= target
    return count == target


def check_ifeval_instruction(iid: str, kw: dict, text: str) -> bool:
    t = text.strip()
    if iid == "punctuation:no_comma":
        return "," not in t
    if iid == "change_case:english_lowercase":
        return t == t.lower() and any(c.isalpha() for c in t)
    if iid == "change_case:english_capital":
        return t == t.upper() and any(c.isalpha() for c in t)
    if iid == "change_case:capital_word_frequency":
        caps = sum(1 for w in re.findall(r"\b[A-Za-z]+\b", t) if w.isupper() and len(w) > 1)
        return check_relation(caps, int(kw.get("capital_frequency", 1)), kw.get("capital_relation", "at least"))
    if iid == "length_constraints:number_words":
        words = re.findall(r"\S+", t)
        return check_relation(len(words), int(kw.get("num_words", 1)), kw.get("relation", "at least"))
    if iid == "length_constraints:number_sentences":
        sents = [s for s in re.split(r"[.!?]+(?:\s+|$)", t) if s.strip()]
        return check_relation(len(sents), int(kw.get("num_sentences", 1)), kw.get("relation", "at least"))
    if iid == "length_constraints:number_paragraphs":
        paras = [p for p in re.split(r"\n\s*\n|\*\*\*", t) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
        n = int(kw.get("nth_paragraph", 1))
        first = (kw.get("first_word") or "").lower()
        if len(paras) < n:
            return False
        m = re.match(r"^[A-Za-z']+", paras[n - 1])
        return bool(m and m.group(0).lower() == first)
    if iid == "keywords:existence":
        low = t.lower()
        return all((w or "").lower() in low for w in (kw.get("keywords") or []))
    if iid == "keywords:forbidden_words":
        low = t.lower()
        return all(not re.search(rf"\b{re.escape(w.lower())}\b", low) for w in (kw.get("forbidden_words") or []))
    if iid == "keywords:frequency":
        w = (kw.get("keyword") or "").lower()
        cnt = len(re.findall(rf"\b{re.escape(w)}\b", t.lower()))
        return check_relation(cnt, int(kw.get("frequency", 1)), kw.get("relation", "at least"))
    if iid == "keywords:letter_frequency":
        ch = (kw.get("letter") or "").lower()
        cnt = t.lower().count(ch)
        return check_relation(cnt, int(kw.get("let_frequency", 1)), kw.get("let_relation", "at least"))
    if iid == "detectable_format:json_format":
        s = t
        m = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.S)
        if m:
            s = m.group(1).strip()
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if iid == "detectable_format:number_highlighted_sections":
        hits = re.findall(r"\*[^*\n]+\*", t)
        return len(hits) >= int(kw.get("num_highlights", 1))
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", t))
    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S", t)
        return len(bullets) == int(kw.get("num_bullets", 1))
    if iid == "detectable_format:multiple_sections":
        spl = kw.get("section_spliter") or "SECTION"
        cnt = len(re.findall(rf"{re.escape(spl)}\s*\d+", t, re.I))
        return cnt >= int(kw.get("num_sections", 1))
    if iid == "detectable_format:constrained_response":
        low = t.lower()
        return any(p in low for p in ("my answer is yes", "my answer is no", "my answer is maybe"))
    if iid == "startend:end_checker":
        ep = (kw.get("end_phrase") or "").strip().lower()
        return t.lower().rstrip(".!\"' ").endswith(ep.rstrip(".!\"' "))
    if iid == "startend:quotation":
        return len(t) >= 2 and t[0] == '"' and t[-1] == '"'
    if iid == "combination:two_responses":
        parts = [p.strip() for p in t.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if iid == "combination:repeat_prompt":
        p = (kw.get("prompt_to_repeat") or "").strip().lower()
        return bool(p) and t.lower().startswith(p)
    if iid == "detectable_content:postscript":
        mk = (kw.get("postscript_marker") or "P.S.").lower()
        return mk in t.lower()
    if iid == "detectable_content:number_placeholders":
        cnt = len(re.findall(r"\[[^\[\]\n]+\]", t))
        return cnt >= int(kw.get("num_placeholders", 1))
    if iid == "language:response_language":
        return len(t) > 10
    return False


def extract_python_block(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else text


def check_livecodebench_stdin(code: str, tests) -> bool:
    for tc in tests:
        inp = str(tc.get("input", ""))
        exp = str(tc.get("output", "")).strip()
        try:
            res = subprocess.run(
                [sys.executable, "-c", code],
                input=inp,
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode != 0:
                return False
            got = res.stdout.strip()
            if got != exp:
                # Normalize trailing spaces per line
                g_lines = [l.rstrip() for l in got.splitlines()]
                e_lines = [l.rstrip() for l in exp.splitlines()]
                if g_lines != e_lines:
                    return False
        except Exception:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--model", default=None)
    ap.add_argument("--evaldata", default="/tmp/evaldata")
    ap.add_argument("--gpqa", type=int, default=0)
    ap.add_argument("--mmlu-pro", type=int, default=0)
    ap.add_argument("--ifeval", type=int, default=0)
    ap.add_argument("--livecodebench", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--label", default="broad")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model = args.model or detect_model(args.url)
    mode_name = ""
    scores = {}

    if args.gpqa > 0:
        rows = [json.loads(l) for _, l in zip(range(args.gpqa), open(f"{args.evaldata}/gpqa_diamond_mc.jsonl"))]
        ok = 0
        for i, r in enumerate(rows):
            msgs = [
                {"role": "system", "content": "Solve concisely and end with your final choice as \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}."},
                {"role": "user", "content": r["problem"]},
            ]
            resp = post_chat(args.url, model, msgs, max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort)
            mode_name = resp.get("timings", {}).get("mode", mode_name)
            ans = resp["choices"][0]["message"].get("content") or ""
            gold = extract_choice(r["solution"], "ABCD")
            pred = extract_choice(ans, "ABCD")
            if pred == gold and gold:
                ok += 1
            if (i + 1) % 10 == 0 or i == 0:
                print(f"[{args.label}] GPQA {i+1}/{len(rows)}: acc={ok}/{i+1}", flush=True)
        scores["gpqa"] = [ok, len(rows)]

    if args.mmlu_pro > 0:
        rows = [json.loads(l) for _, l in zip(range(args.mmlu_pro), open(f"{args.evaldata}/mmlu_pro_test60.jsonl"))]
        letters = "ABCDEFGHIJ"
        ok = 0
        for i, r in enumerate(rows):
            opts = "\n".join(f"({letters[j]}) {opt}" for j, opt in enumerate(r["options"][:10]))
            msgs = [
                {"role": "system", "content": "Choose the single correct option letter. End with \\boxed{LETTER}."},
                {"role": "user", "content": f"{r['question']}\n\n{opts}"},
            ]
            resp = post_chat(args.url, model, msgs, max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort)
            mode_name = resp.get("timings", {}).get("mode", mode_name)
            ans = resp["choices"][0]["message"].get("content") or ""
            gold = str(r["answer"]).strip().upper()
            pred = extract_choice(ans, letters[: len(r["options"])])
            if pred == gold and gold:
                ok += 1
            if (i + 1) % 10 == 0 or i == 0:
                print(f"[{args.label}] MMLU-Pro {i+1}/{len(rows)}: acc={ok}/{i+1}", flush=True)
        scores["mmlu_pro"] = [ok, len(rows)]

    if args.ifeval > 0:
        rows = [json.loads(l) for _, l in zip(range(args.ifeval), open(f"{args.evaldata}/ifeval_60.jsonl"))]
        ok = 0
        for i, r in enumerate(rows):
            msgs = [{"role": "user", "content": r["prompt"]}]
            resp = post_chat(args.url, model, msgs, max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort)
            mode_name = resp.get("timings", {}).get("mode", mode_name)
            ans = resp["choices"][0]["message"].get("content") or ""
            all_ok = True
            for iid, kw in zip(r["instruction_id_list"], r["kwargs"]):
                if not check_ifeval_instruction(iid, kw or {}, ans):
                    all_ok = False
                    break
            if all_ok:
                ok += 1
            if (i + 1) % 10 == 0 or i == 0:
                print(f"[{args.label}] IFEval {i+1}/{len(rows)}: strict_prompt={ok}/{i+1}", flush=True)
        scores["ifeval"] = [ok, len(rows)]

    if args.livecodebench > 0:
        rows = [json.loads(l) for _, l in zip(range(args.livecodebench), open(f"{args.evaldata}/livecodebench_v6_60.jsonl"))]
        ok = 0
        for i, r in enumerate(rows):
            msgs = [
                {"role": "system", "content": "Write a complete, standalone Python 3 solution reading from stdin and writing to stdout. Output ONLY the code inside a ```python``` block."},
                {"role": "user", "content": r["question_content"]},
            ]
            resp = post_chat(args.url, model, msgs, max_tokens=max(args.max_tokens, 768), reasoning_effort=args.reasoning_effort)
            mode_name = resp.get("timings", {}).get("mode", mode_name)
            ans = resp["choices"][0]["message"].get("content") or ""
            code = extract_python_block(ans)
            pub = json.loads(r["public_test_cases"])
            priv_raw = r["private_test_cases"]
            try:
                priv = json.loads(priv_raw)
            except Exception:
                priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv_raw))))
            tests = pub + priv[:12]
            if check_livecodebench_stdin(code, tests):
                ok += 1
            if (i + 1) % 10 == 0 or i == 0:
                print(f"[{args.label}] LiveCodeBench {i+1}/{len(rows)}: pass@1={ok}/{i+1}", flush=True)
        scores["livecodebench"] = [ok, len(rows)]

    summary = {"label": args.label, "model": model, "mode": mode_name, "scores": scores}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    print("\nSUMMARY_JSON:" + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
