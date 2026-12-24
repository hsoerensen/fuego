#!/usr/bin/env python3
"""Fuego Quality v1 (FIRE Score) evaluator for OpenAI-compatible HTTP servers.

Evaluates deterministic, stratified 60-item suites pinned by bench/results/quality_v1_protocol.json:
  - Knowledge:             MMLU-Pro (60 items across all 14 categories, accuracy)
  - Reasoning:             GPQA Diamond (60 items, accuracy)
  - Coding:                LiveCodeBench v6 (30 AtCoder stdin + 30 LeetCode functional, all tests, pass@1)
  - Instruction Following: IFEval (60 items across all 25 instruction types, strict prompt accuracy)

Verifies dataset task_ids_sha256 against the committed protocol manifest at runtime.
"""
import argparse
import base64
import hashlib
import json
import pickle
import re
import subprocess
import sys
import urllib.request
import zlib
from pathlib import Path

try:
    from langdetect import detect as _langdetect_detect
except Exception:
    _langdetect_detect = None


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


# Official IFEval language verification: uses langdetect when installed, otherwise strict script + lexical check
_SCRIPT_RANGES = {
    "ar": (0x0600, 0x06FF), "fa": (0x0600, 0x06FF), "ur": (0x0600, 0x06FF),
    "ru": (0x0400, 0x04FF), "bg": (0x0400, 0x04FF), "uk": (0x0400, 0x04FF),
    "hi": (0x0900, 0x097F), "mr": (0x0900, 0x097F), "ne": (0x0900, 0x097F),
    "bn": (0x0980, 0x09FF), "pa": (0x0A00, 0x0A7F), "gu": (0x0A80, 0x0AFF),
    "ta": (0x0B80, 0x0BFF), "te": (0x0C00, 0x0C7F), "kn": (0x0C80, 0x0CFF),
    "ml": (0x0D00, 0x0D7F), "th": (0x0E00, 0x0E7F), "he": (0x0590, 0x05FF),
    "el": (0x0370, 0x03FF), "ko": (0xAC00, 0xD7AF), "ja": (0x3040, 0x30FF),
    "zh-cn": (0x4E00, 0x9FFF), "zh": (0x4E00, 0x9FFF),
}
_LATIN_STOPWORDS = {
    "en": {"the", "and", "of", "to", "in", "is", "that", "for", "with", "this"},
    "pt": {"de", "que", "em", "para", "com", "uma", "nao", "não", "por", "como", "mais", "dos", "das", "seu", "sua", "são", "você", "também"},
    "fi": {"ja", "on", "ei", "että", "oli", "kun", "tai", "sen", "myös", "vain", "voi", "ovat", "ole", "hän", "se", "kuin", "mutta", "sekä"},
    "es": {"de", "la", "que", "el", "en", "los", "del", "las", "por", "con", "para", "una", "como", "más", "pero", "sus"},
    "fr": {"de", "la", "le", "et", "les", "des", "en", "un", "une", "que", "pour", "dans", "qui", "sur", "pas", "plus", "avec"},
    "de": {"der", "die", "und", "in", "den", "von", "zu", "das", "mit", "sich", "des", "auf", "für", "ist", "nicht", "ein", "eine"},
    "it": {"di", "che", "la", "il", "per", "un", "in", "non", "una", "sono", "con", "dei", "del", "anche", "come", "più"},
    "nl": {"de", "het", "een", "van", "en", "in", "op", "te", "dat", "voor", "met", "zijn", "niet", "ook", "aan"},
    "sw": {"na", "ya", "wa", "kwa", "ni", "katika", "la", "za", "au", "kama", "lakini", "pia", "hii", "hiyo"},
    "id": {"yang", "dan", "di", "ke", "dari", "ini", "untuk", "dengan", "pada", "tidak", "juga", "adalah", "atau"},
    "vi": {"của", "và", "các", "là", "trong", "cho", "không", "được", "với", "một", "những", "người", "có"},
}


def check_response_language(text: str, lang: str) -> bool:
    t = text.strip()
    if len(t) < 5 or not lang:
        return False
    lang = lang.lower()
    if _langdetect_detect is not None:
        try:
            got = _langdetect_detect(t).lower()
            return got == lang or got.split("-")[0] == lang.split("-")[0]
        except Exception:
            return False
    letters = [ch for ch in t if ch.isalpha()]
    if len(letters) < 5:
        return False
    if lang in _SCRIPT_RANGES:
        lo, hi = _SCRIPT_RANGES[lang]
        in_script = sum(1 for ch in letters if lo <= ord(ch) <= hi)
        if in_script / len(letters) < 0.65:
            return False
        if lang == "ur":
            # Urdu uses distinct Nastaliq/retroflex letters (ٹ ڈ ڑ ں ہ ے) or Urdu function words (ہے، کی، کے، میں، اور، کو)
            ur_markers = set("ٹڈڑںہےےۓ")
            ur_words = {"ہے", "ہیں", "کی", "کے", "میں", "اور", "کو", "سے", "کا", "نہیں", "تھا", "تھی"}
            words = set(re.findall(r"[\u0600-\u06FF]+", t))
            return any(ch in ur_markers for ch in t) or len(words & ur_words) >= 2
        if lang == "fa":
            # Persian function words (است، در، به، از، که، را، با، این، برای، می) and absence of Urdu retroflexes
            ur_only = set("ٹڈڑںے")
            if sum(1 for ch in t if ch in ur_only) >= 2:
                return False
            fa_words = {"است", "در", "به", "از", "که", "را", "با", "این", "برای", "یک", "های", "شود"}
            words = set(re.findall(r"[\u0600-\u06FF]+", t))
            return len(words & fa_words) >= 2
        return True
    if lang in _LATIN_STOPWORDS:
        words = [w.lower() for w in re.findall(r"[^\W\d_]+", t, re.UNICODE)]
        if len(words) < 3:
            return False
        target_hits = sum(1 for w in words if w in _LATIN_STOPWORDS[lang])
        en_hits = sum(1 for w in words if w in _LATIN_STOPWORDS["en"])
        if lang != "en" and en_hits > target_hits * 1.2 and en_hits >= 3:
            return False
        return target_hits >= max(2, int(len(words) * 0.06))
    return False


def _count_sentences_ifeval(text: str) -> int:
    # Matches official NLTK sentence boundary behavior closely (abbreviations & decimal numbers preserved)
    cleaned = re.sub(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.", lambda m: m.group(0).replace(".", ""), text)
    cleaned = re.sub(r"(?<=\d)\.(?=\d)", "", cleaned)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned.strip()) if re.search(r"[A-Za-z0-9]", s)]
    return len(sents)


def check_ifeval_instruction(iid: str, kw: dict, text: str) -> bool:
    t = text.strip()
    if iid == "punctuation:no_comma":
        return "," not in t
    if iid == "change_case:english_lowercase":
        return t == t.lower() and any(c.isalpha() for c in t)
    if iid == "change_case:english_capital":
        return t == t.upper() and any(c.isalpha() for c in t)
    if iid == "change_case:capital_word_frequency":
        words = re.findall(r"\b[A-Za-z]+\b", t)
        caps = sum(1 for w in words if w.isupper())
        return check_relation(caps, int(kw.get("capital_frequency", 1)), kw.get("capital_relation", "at least"))
    if iid == "length_constraints:number_words":
        words = re.findall(r"\w+", t)
        return check_relation(len(words), int(kw.get("num_words", 1)), kw.get("relation", "at least"))
    if iid == "length_constraints:number_sentences":
        return check_relation(_count_sentences_ifeval(t), int(kw.get("num_sentences", 1)), kw.get("relation", "at least"))
    if iid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in t.split("***") if p.strip()]
        if len(paras) == 1 and "***" not in t:
            paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
        num_p = kw.get("num_paragraphs")
        if num_p is not None and len(paras) != int(num_p):
            return False
        n = int(kw.get("nth_paragraph", 1))
        first = (kw.get("first_word") or "").strip().lower()
        if len(paras) < n:
            return False
        m = re.match(r"^[^A-Za-z0-9]*([A-Za-z0-9']+)", paras[n - 1])
        return bool(m and m.group(1).lower() == first)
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
        m = re.match(r"^```(?:json)?\s*\n(.*?)```$", s, re.S)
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
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+[^\s*]", t)
        return len(bullets) == int(kw.get("num_bullets", 1))
    if iid == "detectable_format:multiple_sections":
        spl = kw.get("section_spliter") or "SECTION"
        cnt = len(re.findall(rf"\b{re.escape(spl)}\s*\d+", t))
        return cnt >= int(kw.get("num_sections", 1))
    if iid == "detectable_format:constrained_response":
        low = t.lower()
        return any(p in low for p in ("my answer is yes.", "my answer is no.", "my answer is maybe."))
    if iid == "startend:end_checker":
        ep = (kw.get("end_phrase") or "").strip().lower()
        return t.lower().rstrip("\"' ").endswith(ep.rstrip("\"' "))
    if iid == "startend:quotation":
        return len(t) >= 2 and t[0] == '"' and t[-1] == '"'
    if iid == "combination:two_responses":
        parts = [p.strip() for p in t.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if iid == "combination:repeat_prompt":
        p = (kw.get("prompt_to_repeat") or "").strip().lower()
        return bool(p) and t.lower().startswith(p)
    if iid == "detectable_content:postscript":
        mk = (kw.get("postscript_marker") or "P.S.").strip()
        pat = re.escape(mk).replace(r"\.", r"\.?")
        return bool(re.search(rf"(?m)(?:^|\s){pat}", t, re.I))
    if iid == "detectable_content:number_placeholders":
        cnt = len(re.findall(r"\[[^\[\]\n]+\]", t))
        return cnt >= int(kw.get("num_placeholders", 1))
    if iid == "language:response_language":
        return check_response_language(t, kw.get("language") or "")
    return False


def extract_python_block(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else text


def decode_lcb_tests(row: dict):
    pub = json.loads(row["public_test_cases"])
    priv_raw = row["private_test_cases"]
    try:
        priv = json.loads(priv_raw)
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv_raw))))
    return pub + priv


_LCB_STDIN_HARNESS = r"""
import io, json, sys, traceback
payload = json.loads(sys.stdin.read())
code = payload["code"]
tests = payload["tests"]
compiled = compile(code, "<solution>", "exec")
for idx, tc in enumerate(tests):
    old_in, old_out = sys.stdin, sys.stdout
    sys.stdin = io.StringIO(str(tc.get("input", "")))
    buf = io.StringIO()
    sys.stdout = buf
    ns = {"__name__": "__main__"}
    try:
        exec(compiled, ns)
    except SystemExit as e:
        if e.code not in (None, 0):
            sys.stdin, sys.stdout = old_in, old_out
            sys.exit(1)
    except Exception:
        sys.stdin, sys.stdout = old_in, old_out
        sys.exit(1)
    finally:
        sys.stdin, sys.stdout = old_in, old_out
    got = buf.getvalue().strip()
    exp = str(tc.get("output", "")).strip()
    if got != exp:
        g_lines = [l.rstrip() for l in got.splitlines()]
        e_lines = [l.rstrip() for l in exp.splitlines()]
        if g_lines != e_lines:
            sys.exit(1)
sys.exit(0)
"""

_LCB_FUNC_HARNESS = r"""
import collections, functools, heapq, itertools, json, math, re, sys, typing
from typing import *
payload = json.loads(sys.stdin.read())
code = payload["code"]
fn_name = payload["func_name"]
tests = payload["tests"]
ns = {
    "__name__": "__main__",
    "List": List, "Optional": Optional, "Dict": Dict, "Set": Set, "Tuple": Tuple, "Any": Any,
    "collections": collections, "functools": functools, "heapq": heapq, "itertools": itertools, "math": math, "re": re,
}
try:
    exec(compile(code, "<solution>", "exec"), ns)
    if "Solution" in ns and hasattr(ns["Solution"], fn_name):
        fn = getattr(ns["Solution"](), fn_name)
    elif fn_name in ns:
        fn = ns[fn_name]
    else:
        sys.exit(1)
    for tc in tests:
        raw_in = str(tc.get("input", "")).strip()
        args = [json.loads(line) for line in raw_in.splitlines() if line.strip() != ""]
        exp = json.loads(str(tc.get("output", "")).strip())
        got = fn(*args)
        if isinstance(exp, float) and isinstance(got, (int, float)):
            if abs(float(got) - exp) > 1e-5:
                sys.exit(1)
        elif got != exp:
            sys.exit(1)
except Exception:
    sys.exit(1)
sys.exit(0)
"""


def check_livecodebench(row: dict, code: str) -> bool:
    tests = decode_lcb_tests(row)
    if not tests:
        return False
    ttype = tests[0].get("testtype", "stdin")
    meta = row.get("metadata") or "{}"
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    if ttype == "functional":
        fn_name = meta.get("func_name", "")
        if not fn_name:
            return False
        payload = json.dumps({"code": code, "func_name": fn_name, "tests": tests})
        harness = _LCB_FUNC_HARNESS
    else:
        payload = json.dumps({"code": code, "tests": tests})
        harness = _LCB_STDIN_HARNESS
    try:
        res = subprocess.run(
            [sys.executable, "-c", harness],
            input=payload,
            capture_output=True,
            text=True,
            timeout=12,
        )
        return res.returncode == 0
    except Exception:
        return False


def verify_task_ids_digest(suite_name: str, rows: list, protocol: dict) -> str:
    if suite_name == "mmlu_pro":
        ids = [str(r["question_id"]) for r in rows]
    elif suite_name == "gpqa":
        ids = [hashlib.sha256(r["problem"].encode("utf-8")).hexdigest()[:16] for r in rows]
    elif suite_name == "livecodebench":
        ids = [str(r["question_id"]) for r in rows]
    elif suite_name == "ifeval":
        ids = [str(r["key"]) for r in rows]
    else:
        raise ValueError(f"Unknown suite {suite_name}")
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()
    if protocol:
        spec = protocol["suites"][suite_name]
        if len(rows) != spec["total"]:
            raise RuntimeError(f"{suite_name}: count {len(rows)} != protocol total {spec['total']}")
        if digest != spec["task_ids_sha256"]:
            raise RuntimeError(f"{suite_name}: task_ids_sha256 {digest} != protocol {spec['task_ids_sha256']}")
    return digest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--model", default=None)
    ap.add_argument("--evaldata", default="/tmp/evaldata")
    ap.add_argument("--protocol", default=None, help="Path to bench/results/quality_v1_protocol.json")
    ap.add_argument("--gpqa", type=int, default=0)
    ap.add_argument("--mmlu-pro", type=int, default=0)
    ap.add_argument("--ifeval", type=int, default=0)
    ap.add_argument("--livecodebench", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--topology", default=None)
    ap.add_argument("--weights-revision", default=None)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--label", default="broad")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    protocol = None
    protocol_sha256 = None
    if args.protocol:
        p = Path(args.protocol)
        raw_p = p.read_bytes()
        protocol_sha256 = hashlib.sha256(raw_p).hexdigest()
        protocol = json.loads(raw_p.decode("utf-8"))

    model = args.model or detect_model(args.url)
    mode_name = ""
    scores = {}
    digests = {}

    if args.gpqa > 0:
        path = f"{args.evaldata}/gpqa_v1_60.jsonl"
        rows = [json.loads(l) for _, l in zip(range(args.gpqa), open(path, encoding="utf-8"))]
        digests["gpqa"] = verify_task_ids_digest("gpqa", rows, protocol)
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
        path = f"{args.evaldata}/mmlu_pro_v1_60.jsonl"
        rows = [json.loads(l) for _, l in zip(range(args.mmlu_pro), open(path, encoding="utf-8"))]
        digests["mmlu_pro"] = verify_task_ids_digest("mmlu_pro", rows, protocol)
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
        path = f"{args.evaldata}/ifeval_v1_60.jsonl"
        rows = [json.loads(l) for _, l in zip(range(args.ifeval), open(path, encoding="utf-8"))]
        digests["ifeval"] = verify_task_ids_digest("ifeval", rows, protocol)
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
        path = f"{args.evaldata}/livecodebench_v1_60.jsonl"
        rows = [json.loads(l) for _, l in zip(range(args.livecodebench), open(path, encoding="utf-8"))]
        digests["livecodebench"] = verify_task_ids_digest("livecodebench", rows, protocol)
        ok = 0
        for i, r in enumerate(rows):
            starter = (r.get("starter_code") or "").strip()
            if starter:
                sys_msg = "Complete the Python 3 solution using the given starter code. Output ONLY the complete code inside a ```python``` block."
                user_msg = f"{r['question_content']}\n\nStarter code:\n```python\n{starter}\n```"
            else:
                sys_msg = "Write a complete, standalone Python 3 solution reading from stdin and writing to stdout. Output ONLY the code inside a ```python``` block."
                user_msg = r["question_content"]
            msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
            resp = post_chat(args.url, model, msgs, max_tokens=max(args.max_tokens, 768), reasoning_effort=args.reasoning_effort)
            mode_name = resp.get("timings", {}).get("mode", mode_name)
            ans = resp["choices"][0]["message"].get("content") or ""
            code = extract_python_block(ans)
            if check_livecodebench(r, code):
                ok += 1
            if (i + 1) % 10 == 0 or i == 0:
                print(f"[{args.label}] LiveCodeBench {i+1}/{len(rows)}: pass@1={ok}/{i+1}", flush=True)
        scores["livecodebench"] = [ok, len(rows)]

    summary = {"label": args.label, "model": model, "mode": mode_name, "scores": scores, "task_ids_sha256": digests}
    if args.topology:
        summary["topology"] = args.topology
    if protocol_sha256 and args.weights_revision and args.quantization:
        summary["index_v1"] = {
            "protocol_sha256": protocol_sha256,
            "weights_revision": args.weights_revision,
            "quantization": args.quantization,
        }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    print("\nSUMMARY_JSON:" + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
