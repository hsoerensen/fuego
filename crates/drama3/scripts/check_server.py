#!/usr/bin/env python3
"""Checks a running `fuego-drama3 serve` on the real weights. Standard library only.

  check_server.py --url http://127.0.0.1:8080 --revision COMMIT --scene scene.json --clips DIR [--program DIR]

scene.json: {"characters": {"0": {"wav": NAME, "text": TRANSCRIPT}, ...}, "lines": [["0", TEXT], ...]}, at least two characters.
--revision is the commit under test, all 40 characters; a server of any other commit is an error before the first check.
--program holds NN.json, the records `drama3` wrote for the lines alone, with seed 100 + NN and codes from `drama3-encode`; the
server must make the same codes. two.json there is line 00 with the clips of the first two characters, in their order, as one voice.

Only a scene with "return": "lines" gives the codes of its lines. For the answers of /v1/audio/speech this script compares the
sound instead: byte for byte for whole lines, up to rounding for streamed ones. Not checked here, because no answer shows it:
- the codes of streamed lines, and of whole ones that speak together outside a scene: `drama3-batch-check` compares the codes of
  lines alone and together
- the prompt rows and the settings that the server used: with --program, equal codes stand for them
- whether a voice was read or was saved: the tests in src/server/tests.rs count that with a stand-in for the engine
"""
import argparse, array, base64, concurrent.futures as cf, http.client, io, json, math, pathlib, re, sys, threading, time, urllib.parse, wave


def revision(text):
    if not re.fullmatch("[0-9a-f]{40}", text):
        raise argparse.ArgumentTypeError("not a commit of 40 characters")
    return text


a = argparse.ArgumentParser()
for name in ("--url", "--scene", "--clips"):
    a.add_argument(name, required=True)
a.add_argument("--revision", required=True, type=revision)
a.add_argument("--program")
a = a.parse_args()
scene = json.loads(pathlib.Path(a.scene).read_text())
where = urllib.parse.urlparse(a.url).netloc
bad = 0


def check(name, ok, note=""):
    global bad
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + str(note) if note != '' else ''}", flush=True)


def body(i, **more):
    who, text = scene["lines"][i]
    c = scene["characters"][str(who)]
    data = base64.b64encode((pathlib.Path(a.clips) / c["wav"]).read_bytes()).decode()
    return {"input": text, "references": [{"data": data, "text": c["text"]}], "seed": 100 + i, **more}


def call(method, path, sent=None):
    c = http.client.HTTPConnection(where, timeout=300)
    c.request(method, path, json.dumps(sent) if sent is not None else None, {"Content-Type": "application/json"})
    return c, c.getresponse()


def speak(sent):
    """status, headers, body, whether the body came to its end"""
    c, r = call("POST", "/v1/audio/speech", sent)
    try:
        out = r.status, r.headers, r.read(), True
    except http.client.IncompleteRead as e:
        out = r.status, r.headers, e.partial, False
    c.close()
    return out


def health():
    c, r = call("GET", "/health")
    out = json.loads(r.read())
    c.close()
    return out


def single(i, seed=None, **more):
    """One line as a scene of its own: status, sound, codes, text"""
    line = {"character": "x", "input": scene["lines"][i][1], "seed": 100 + i if seed is None else seed}
    references = more.pop("references", None) or body(i)["references"]
    c, r = call("POST", "/v1/experimental/drama3/scenes", {"characters": [{"name": "x", "references": references}], "lines": [{**line, **more}], "return": "lines"})
    status, got = r.status, json.loads(r.read())
    c.close()
    got = got["lines"][0] if status == 200 else {}
    return (status, base64.b64decode(got["audio"]), got["take"]["codes"], got["take"]["input"]) if "take" in got else (status, b"", None, None)


def most_at_once(work):
    """What `work` returns, and the most lines that /health showed speaking meanwhile"""
    most, over = 0, threading.Event()

    def look():
        nonlocal most
        while not over.is_set():
            most = max(most, health()["speaking"])
            time.sleep(0.02)

    looks = threading.Thread(target=look)
    looks.start()
    try:
        return work(), most
    finally:
        over.set()
        looks.join()


def pcm(wav):
    with wave.open(io.BytesIO(wav)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (44100, 1, 2)
        return w.readframes(w.getnframes())


def distance(x, y):
    """Relative RMS difference of two PCM16 sounds of the same length."""
    x, y = array.array("h", x), array.array("h", y)
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(x, y)) / max(1, sum(p * p for p in x)))


def until_idle(what):
    t = time.time()
    while (h := health())["speaking"] or h["waiting"]:
        if time.time() - t > 20:
            return check(what, False, h)
        time.sleep(0.05)
    check(what, True, f"{time.time() - t:.2f} s")


n = min(12, len(scene["lines"]))
served = health()["engine"]["commit"]
if served != a.revision:
    sys.exit(f"the server is of commit {served}, not {a.revision}")
check("health", health()["status"] == "ok", health())
alone = [speak(body(i)) for i in range(n)]
check("lines alone", all(x[0] == 200 for x in alone), [x[0] for x in alone])
records = [single(i) for i in range(n)]
codes = [r[2] for r in records]
check("the same lines with their codes: the same sound", all(r[0] == 200 and r[1] == x[2] and r[3] == scene["lines"][i][1] for i, (r, x) in enumerate(zip(records, alone))))
check("the sound has the length of the codes", all(c and len(pcm(x[2])) == len(c[0]) * 4096 for x, c in zip(alone, codes)))
if a.program:
    made = {int(p.stem): json.loads(p.read_text()) for p in pathlib.Path(a.program).glob("[0-9]*.json") if p.stem.isdigit()}
    same = {i: (m["text"], m["seed"], m["codes"]) == (scene["lines"][i][1], 100 + i, codes[i]) for i, m in sorted(made.items()) if i < n}
    check(f"same codes as the program, {len(same)} lines", bool(same) and all(same.values()), same)
    # Two different clips and transcripts make one voice, so both have to count, each with its own words.
    first, second = [{"data": base64.b64encode((pathlib.Path(a.clips) / c["wav"]).read_bytes()).decode(), "text": c["text"]} for c in list(scene["characters"].values())[:2]]
    by_program = json.loads((pathlib.Path(a.program) / "two.json").read_text())
    for name, references, equal in (("as the program", [first, second], True), ("in the other order: not that", [second, first], False)):
        x = single(0, references=references)
        check(f"a voice of two different clips, {name}", x[0] == 200 and x[2] is not None and equal == (x[2] == by_program["codes"]), x[0])
with cf.ThreadPoolExecutor(n) as pool:
    together, most = most_at_once(lambda: list(pool.map(lambda i: speak(body(i)), range(n))))
    streams, most_streams = most_at_once(lambda: list(pool.map(lambda i: speak(body(i, stream=True, response_format="pcm")), range(n))))
for name, takes, k in (("together", together, most), ("streamed together", streams, most_streams)):
    check(f"{name}: every line is complete, and more than one spoke at once", all(x[0] == 200 and x[3] for x in takes) and k > 1, f"up to {k} seen at once")
check("together: the sound of each line alone, byte for byte", all(x[2] == y[2] for x, y in zip(together, alone)))
far = [distance(pcm(x[2]), y[2]) if len(pcm(x[2])) == len(y[2]) else 9 for x, y in zip(alone, streams)]
check("streamed: the sound of the whole line", max(far) < 0.01, f"largest difference {max(far):.1e}")
status, _, text, _ = speak(body(0, max_new_tokens=5))
check("a cut line is an error", status == 422 and json.loads(text)["error"]["code"] == "cut", status)
status, _, sound, whole = speak(body(0, max_new_tokens=5, stream=True, response_format="pcm"))
check("a cut stream breaks off", (status, whole, len(sound)) == (200, False, 5 * 4096), (status, whole, len(sound)))
c, r = call("POST", "/v1/audio/speech", body(0, stream=True, response_format="pcm"))
r.read(4096)
r.close(); c.close()
until_idle("a client that leaves frees its slot")
people = [{"name": str(k), "references": body(next(i for i, l in enumerate(scene["lines"]) if str(l[0]) == str(k)))["references"]} for k in scene["characters"]]
lines = [{"character": str(who), "input": text, "seed": 100 + i} for i, (who, text) in enumerate(scene["lines"][:n])]


def speak_scene(**more):
    c, r = call("POST", "/v1/experimental/drama3/scenes", {"characters": people, "lines": lines, **more})
    out = r.status, r.read()
    c.close()
    return out


status, got = speak_scene(**{"return": "lines"})
made = json.loads(got)["lines"]
check("scene, single lines: each line as alone", status == 200 and len(made) == n and all(base64.b64decode(x["audio"]) == y[2] and x["take"]["codes"] == z for x, y, z in zip(made, alone, codes)))
status, got = speak_scene(pause_ms=250)
gap = bytes(44100 // 4 * 2)
check("scene, one file: the lines with the pause between them", status == 200 and pcm(got) == gap.join(pcm(x[2]) for x in alone))
other, fresh, redone = single(0, 999), single(0, 999, previous_take=made[0]["take"], fresh=True), single(0, 999, previous_take=made[0]["take"])
check("a fresh redo hears no earlier take: the line as without one", other[0] == fresh[0] == 200 and other[2] is not None and other[1:3] == fresh[1:3])
check("a redo hears the earlier take: another line than without it", redone[0] == 200 and redone[2] is not None and redone[2] != other[2])


def forget(references):
    c, r = call("POST", "/v1/experimental/drama3/voices/delete", {"references": references})
    r.read(); c.close()
    return r


r = forget(body(0)["references"])
again = speak(body(0))
check("after its voice was deleted, a line sounds the same", (r.status, again[0]) == (200, 200) and again[2] == alone[0][2], r.status)
for streams_beside in (0, 2):
    # Lines that share a voice which has to be read start together.
    for one in people:
        forget(one["references"])
    beside = [call("POST", "/v1/audio/speech", body(i, stream=True, response_format="pcm")) for i in range(streams_beside)]
    for _, r in beside:
        r.read(4096)
    if beside:
        for one in people:
            forget(one["references"])
    status, got = speak_scene(**{"return": "lines"})
    made = json.loads(got)["lines"]
    check(f"scene with new voices beside {streams_beside} streams: each line as alone",
          status == 200 and len(made) == n and all(base64.b64decode(x["audio"]) == y[2] and x["take"]["codes"] == z for x, y, z in zip(made, alone, codes)))
    for c, r in beside:
        r.close(); c.close()
places = 60
with cf.ThreadPoolExecutor(places) as pool:
    many = list(pool.map(lambda k: speak(body(k % n)), range(places)))
full = [x for x in many if x[0] == 503]
check("more requests than places: 503 with Retry-After, the others speak", 0 < len(full) < places and all(x[1]["Retry-After"] for x in full) and all(x[0] in (200, 503) for x in many), f"{len(full)} of {places} refused")
check("  and those have the right sound", all(x[2] == alone[k % n][2] for k, x in enumerate(many) if x[0] == 200))
until_idle("the server is idle again")
print("FAILED" if bad else "ALL PASS", bad or "")
sys.exit(bool(bad))
