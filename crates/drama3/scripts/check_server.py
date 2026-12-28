#!/usr/bin/env python3
"""Checks a running `fuego-drama3 serve` on the real weights. Standard library only.

  check_server.py --url http://127.0.0.1:8080 --scene scene.json --clips DIR --takes DIR [--program DIR]

scene.json: {"characters": {"0": {"wav": NAME, "text": TRANSCRIPT}, ...}, "lines": [["0", TEXT], ...]}, at least two characters.
--takes is the folder the server was started with. --program holds NN.json, the records `drama3` wrote for the lines alone, with
seed 100 + NN and codes from `drama3-encode`; the server must make the same codes. two.json there is line 00 with the clips of
the first two characters, in their order, as one voice.
"""
import argparse, array, base64, concurrent.futures as cf, hashlib, http.client, io, json, math, pathlib, sys, time, urllib.parse, wave

a = argparse.ArgumentParser()
for name in ("--url", "--scene", "--clips", "--takes"):
    a.add_argument(name, required=True)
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


def record(headers):
    return json.loads((pathlib.Path(a.takes) / f"{headers['x-fuego-take']}.json").read_text())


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
check("health", health()["status"] == "ok", health())
alone = [speak(body(i)) for i in range(n)]
check("lines alone", all(x[0] == 200 for x in alone), [x[0] for x in alone])
records = [record(x[1]) for x in alone]
check("every line has its text and ended by itself", all(r["text"] == scene["lines"][i][1] and r["finish_reason"] == "stop" for i, r in enumerate(records)))
check("the sound has the length of the codes", all(len(pcm(x[2])) == len(r["frames"]) * 4096 for x, r in zip(alone, records)))
if a.program:
    made = {int(p.stem): json.loads(p.read_text()) for p in pathlib.Path(a.program).glob("[0-9]*.json") if p.stem.isdigit()}
    same = {i: all(m[k] == records[i][k] for k in ("text", "seed", "prompt", "frames", "codes", "finish_reason", "temperature", "top_p", "top_k", "repeat_rule", "frame_limit")) for i, m in sorted(made.items()) if i < n}
    check(f"same prompt, codes and settings as the program, {len(same)} lines", bool(same) and all(same.values()), same)
    # Two different clips and transcripts make one voice, so both have to count, each with its own words.
    first, second = [{"data": base64.b64encode((pathlib.Path(a.clips) / c["wav"]).read_bytes()).decode(), "text": c["text"]} for c in list(scene["characters"].values())[:2]]
    by_program = json.loads((pathlib.Path(a.program) / "two.json").read_text())
    for name, references, equal in (("as the program", [first, second], True), ("in the other order: not that", [second, first], False)):
        x = speak(body(0, references=references))
        y = record(x[1]) if x[0] == 200 else {}
        check(f"a voice of two different clips, {name}", x[0] == 200 and equal == all(y[k] == by_program[k] for k in ("seed", "prompt", "frames", "codes")), x[0])
with cf.ThreadPoolExecutor(n) as pool:
    together = list(pool.map(lambda i: speak(body(i)), range(n)))
    streams = list(pool.map(lambda i: speak(body(i, stream=True, response_format="pcm")), range(n)))
for name, takes in (("together", together), ("streamed together", streams)):
    r = [record(x[1]) for x in takes]
    check(f"{name}: the codes of each line alone, and more than one at once", all(x[0] == 200 and x[3] and y["frames"] == z["frames"] for x, y, z in zip(takes, r, records)) and max(y["largest_batch"] for y in r) > 1, f"up to {max(y['largest_batch'] for y in r)} at once")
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
check("scene, single lines: each line as alone", status == 200 and all(base64.b64decode(x["audio"]) == y[2] and x["take"]["codes"] == z["codes"] for x, y, z in zip(made, alone, records)))
status, got = speak_scene(pause_ms=250)
gap = bytes(44100 // 4 * 2)
check("scene, one file: the lines with the pause between them", status == 200 and pcm(got) == gap.join(pcm(x[2]) for x in alone))
for fresh in (False, True):
    status, got = speak_scene(**{"return": "lines", "lines": [{**lines[0], "seed": 999, "previous_take": made[0]["take"], "fresh": fresh}]})
    r = json.loads((pathlib.Path(a.takes) / f"{json.loads(got)['lines'][0]['name']}.json").read_text())
    heard = r["earlier_takes"]
    original = hashlib.sha256((pathlib.Path(a.takes) / f"{made[0]['name']}.json").read_bytes()).hexdigest()
    # Lines with the same seed have the same codes, so several records may stand for the original.
    twins = {hashlib.sha256(p.read_bytes()).hexdigest() for p in pathlib.Path(a.takes).glob("take??????.json") if json.loads(p.read_text())["codes"] == made[0]["take"]["codes"]}
    check("a fresh redo hears no earlier take" if fresh else "a redo hears the earlier take and names it",
          r["made"] == "alone" and not heard if fresh else r["made"] == "redone" and original in twins and [h["sha256"] in twins for h in heard] == [True])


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
    states = [json.loads((pathlib.Path(a.takes) / f"{x['name']}.json").read_text())["voice_state"] for x in made]
    check(f"scene with new voices beside {streams_beside} streams: each line as alone",
          status == 200 and len(made) == n and all(base64.b64decode(x["audio"]) == y[2] and x["take"]["codes"] == z["codes"] for x, y, z in zip(made, alone, records)), states)
    # Without streams all lines start together, so none can have a saved voice.
    check("  and voices were read for it", "fresh" in states if streams_beside else set(states) == {"fresh"}, states.count("fresh"))
    for c, r in beside:
        r.close(); c.close()
places = 60
with cf.ThreadPoolExecutor(places) as pool:
    many = list(pool.map(lambda k: speak(body(k % n)), range(places)))
full = [x for x in many if x[0] == 503]
check("more requests than places: 503 with Retry-After, the others speak", full and all(x[1]["Retry-After"] for x in full) and all(x[0] in (200, 503) for x in many), f"{len(full)} of {places} refused")
check("  and those have the right sound", all(x[2] == alone[k % n][2] for k, x in enumerate(many) if x[0] == 200))
until_idle("the server is idle again")
print("FAILED" if bad else "ALL PASS", bad or "")
sys.exit(bool(bad))
