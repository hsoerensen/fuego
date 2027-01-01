#!/usr/bin/env python3
"""An example client: speaks a scene with "return": "stream" and plays or writes it while it is made. Standard library only.

  play_scene.py scene.json [--url http://127.0.0.1:8080] [--out scene.wav] [--takes takes.json] [--play] [--pause-ms 300]

scene.json is the body of a request to /v1/experimental/drama3/scenes, without pause_ms: use --pause-ms. A reference
may have "file", the path of a WAV beside scene.json, instead of "data". --takes writes for each line its seed and `redo`, a line for another scene.json that speaks it again.
--play needs a player that takes 16 bit PCM, mono, 44.1 kHz from a pipe: aplay, or the command given to it. afplay takes only files.
The last line on stdout is the longest silence that a listener hears beside the pauses, by the times at which the sound came here, not
measured at the loudspeaker. A pause also gives the server time, so --pause-ms 0 is the strictest check for gaps.
The exit status is 0 only if every line of the scene came whole.
"""
import argparse, base64, http.client, json, pathlib, queue, shlex, shutil, subprocess, sys, threading, time, urllib.parse, wave

RATE, WIDTH = 44100, 2
APLAY = f"aplay -q -t raw -f S16_LE -c 1 -r {RATE}"


def said(response):
    """What the server says and when it came: ("sound", line, PCM), ("take" or "error", line, the object), ("done", None, None).
    Only this function knows the form of the answer. It ends without "done" if the connection breaks off."""
    try:
        for text in iter(response.readline, b""):
            now = time.perf_counter()
            if not text.endswith(b"\n"):
                return
            x = json.loads(text)
            if "audio" in x:
                yield now, "sound", x["line"], base64.b64decode(x["audio"])
            else:
                kind = next(k for k in ("take", "error", "done") if k in x)
                yield now, kind, x.get("line"), x
    except (OSError, http.client.HTTPException) as e:
        print(f"the connection broke off: {e!r}", file=sys.stderr)


class Listener:
    """Starts `wait` seconds after the first piece, and hears nothing whenever the next one is not there in time"""
    def __init__(self, wait):
        self.wait, self.until, self.silence, self.where = wait, None, 0, ""

    def gets(self, now, pcm, where):
        if self.until is None:
            self.until = now + self.wait
        if now - self.until > self.silence:
            self.silence, self.where = now - self.until, where
        self.until = max(self.until, now) + len(pcm) / WIDTH / RATE


def play(player, blocks, start):
    """Gives the player all blocks until None, from the time `start` on"""
    time.sleep(max(0, start - time.perf_counter()))
    try:
        while (pcm := blocks.get()) is not None:
            player.stdin.write(pcm)
            player.stdin.flush()
        player.stdin.close()
    except OSError:
        print("THE PLAYER ENDED EARLY", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", type=pathlib.Path)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--out", type=pathlib.Path)
    p.add_argument("--takes", type=pathlib.Path)
    p.add_argument("--play", nargs="?", const=APLAY, metavar="COMMAND")
    p.add_argument("--pause-ms", type=int, default=300)
    a = p.parse_args()
    if a.pause_ms < 0:
        p.error("--pause-ms must not be negative")
    if urllib.parse.urlparse(a.url).scheme != "http":
        p.error("--url must begin with http://; the server has no TLS")
    if a.play is not None and not (a.play.split() and shutil.which(shlex.split(a.play)[0])):
        p.error(f"no such player here: {a.play}; use --out, or name another after --play")
    for file in (a.out, a.takes):
        if file and file.exists():
            p.error(f"{file} is there already")
    scene = json.loads(a.scene.read_text())
    for reference in (r for c in scene["characters"] for r in c["references"] if "file" in r):
        reference["data"] = base64.b64encode((a.scene.parent / reference.pop("file")).read_bytes()).decode()
    lines, pause = scene["lines"], bytes(RATE * a.pause_ms // 1000 * WIDTH)

    connection = http.client.HTTPConnection(urllib.parse.urlparse(a.url).netloc, timeout=300)
    connection.request("POST", "/v1/experimental/drama3/scenes", json.dumps({**scene, "return": "stream"}), {"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        sys.exit(f"REFUSED: {response.status} {response.read().decode(errors='replace')}")
    wait = int(response.headers["x-fuego-play-after-ms"]) / 1000

    listener, ends, seconds, done = Listener(wait), {}, [0] * len(lines), False
    out = a.out and wave.open(str(a.out), "wb")
    if out:
        out.setparams((1, WIDTH, RATE, 0, "NONE", ""))
    player, blocks, playing = a.play and subprocess.Popen(shlex.split(a.play), stdin=subprocess.PIPE), queue.Queue(), None

    def hear(now, pcm, where):
        nonlocal playing
        listener.gets(now, pcm, where)
        if out:
            out.writeframes(pcm)
        if player:
            blocks.put(pcm)
            if not playing:
                playing = threading.Thread(target=play, args=(player, blocks, now + wait), daemon=True)
                playing.start()

    for now, kind, i, what in said(response):
        if kind == "done":
            done = True
        elif kind == "sound":
            hear(now, what, f"{'inside' if seconds[i] else 'before'} line {i}")
            seconds[i] += len(what) / WIDTH / RATE
        else:
            ends[i] = what
            if kind == "take":
                print(f"line {i}: {lines[i]['character']}, {seconds[i]:.1f} s, seed {what['seed']}", flush=True)
            else:
                word = "WAS CUT" if what["error"]["code"] == "cut" else "FAILED"
                print(f"LINE {i} {word} after {seconds[i]:.1f} s: {what['error']['message']}", file=sys.stderr)
            if seconds[i] and pause and i + 1 < len(lines):
                hear(now, pause, f"after line {i}")
    connection.close()
    if out:
        out.close()
    if a.takes:
        a.takes.write_text(json.dumps([{"line": i, "seed": x["seed"], **({"redo": {"character": lines[i]["character"], "input": x["take"]["input"], "previous_take": x["take"]}}
                                       if "take" in x else {"error": x["error"]})} for i, x in sorted(ends.items())], indent=1))
    if player:
        blocks.put(None)
        if playing:
            playing.join()
        else:
            player.stdin.close()
        player.wait()
    print(f"longest silence: {listener.silence * 1000:.0f} ms {listener.where}".rstrip())
    missing = [i for i in range(len(lines)) if i not in ends]
    if not done or missing:
        sys.exit(f"INCOMPLETE: {'the end' if not done else 'an end'} of the answer is missing; lines without an end: {missing}")
    if bad := [i for i, x in ends.items() if "error" in x]:
        sys.exit(f"NOT ALL LINES ARE WHOLE: {bad}")


if __name__ == "__main__":
    main()
