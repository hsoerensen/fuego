#!/usr/bin/env python3
"""An example client: speaks a scene with "return": "stream" and plays or writes it while it is made. Standard library only.

  python3 crates/drama3/scripts/play_scene.py scene.json [--url http://127.0.0.1:8080] [--out scene.wav] [--takes takes.json] [--play] [--pause-ms 300]

scene.json is the body of a request to /v1/experimental/drama3/scenes, without pause_ms: use --pause-ms. A reference
may have "file", the path of a WAV on this machine, from the folder of scene.json, instead of "data". The client sends that file to the server,
so read a scene.json from somebody else before you use it. --takes writes for each line its seed and `redo`, a line for another scene.json that speaks it again.
--play needs a player that takes 16 bit PCM, mono, 44.1 kHz from a pipe: aplay, or the command given to it. afplay takes only files.
The last line on stdout is the longest silence that a listener hears beside the pauses, by the times at which the sound came here, not
measured at the loudspeaker. A pause also gives the server time, so --pause-ms 0 is the strictest check for gaps.
The exit status is 0 only if every line came whole, the answer came to its end, and the player, if there is one,
did not close its input early and ended with 0. What it did with the sound cannot be seen from here.
"""
import argparse, base64, http.client, json, os, pathlib, queue, shlex, shutil, subprocess, sys, threading, time, urllib.parse, wave

RATE, WIDTH, FRAME = 44100, 2, 2048  # FRAME: samples of sound for each frame of the codes
CODEBOOKS, CODES = 10, 4096
APLAY = f"aplay -q -t raw -f S16_LE -c 1 -r {RATE}"


class BrokenOff(Exception):
    """The answer is not whole: it ended before the end of its body, or it is out of order"""


def texts(response):
    """The lines of text of the answer, to the end of its body. readline() of http.client takes a connection that breaks off
    between two chunks for the end, read1() does not. Only a cut in the last CRLF, after the 0 chunk, is not seen; nothing of the scene is missing then."""
    if not response.chunked:
        raise BrokenOff("the answer is not chunked, so nobody could tell whether it is whole")
    rest = b""
    try:
        while piece := response.read1(1 << 16):
            *whole, rest = (rest + piece).split(b"\n")
            yield from whole
    except (OSError, http.client.HTTPException) as e:
        raise BrokenOff(f"the connection broke off: {e!r}") from e
    if rest:
        raise BrokenOff("the answer ends inside a line of text")


def said(response):
    """What the server says and when it came: ("sound", line, PCM), ("take" or "error", line, the object), ("done", None, None).
    Only this function knows the form of the answer. BrokenOff if it does not come to its end, also after "done"."""
    for text in texts(response):
        now = time.perf_counter()
        try:
            x = json.loads(text)
            kind = next((k for k in ("audio", "take", "error", "done") if k in x), None)
            if kind == "audio":
                one = now, "sound", x["line"], base64.b64decode(x["audio"], validate=True)
            elif kind == "done":
                one = now, kind, None, x
            else:
                one = now, kind, x["line"], {"seed": x["seed"], kind: x[kind]}
                if kind == "error":
                    x["error"]["code"], x["error"]["message"]
        except (ValueError, TypeError, KeyError) as e:
            raise BrokenOff(f"a line of text that is no answer of the server: {e!r}") from e
        yield one


def frames(take):
    """The frames of a take that the server accepts as previous_take, or 0"""
    codes = take.get("codes") if isinstance(take, dict) and isinstance(take.get("input"), str) else None
    if not isinstance(codes, list) or len(codes) != CODEBOOKS or not all(isinstance(c, list) and len(c) == len(codes[0]) for c in codes):
        return 0
    return len(codes[0]) if all(type(v) is int and 0 <= v < CODES for c in codes for v in c) else 0


def create(*paths):
    """Opens a new file for each path that is not None, or none at all. A file that is there is never written over."""
    files = []
    try:
        for path in paths:
            files.append(path and open(path, "xb"))
    except OSError as e:
        for f in filter(None, files):
            f.close()
            os.unlink(f.name)
        sys.exit(f"cannot create {e.filename}: {e.strerror}")
    return files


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


def play(player, blocks, start, faults):
    """Gives the player all blocks until None, from the time `start` on. Adds to `faults` if it does not take them all"""
    time.sleep(max(0, start - time.perf_counter()))
    try:
        while (pcm := blocks.get()) is not None:
            player.stdin.write(pcm)
            player.stdin.flush()
        if player.poll() is not None:
            raise BrokenPipeError
        player.stdin.close()
    except OSError:
        faults.append("the player ended early")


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
    if a.out and a.takes and a.out.resolve() == a.takes.resolve():
        p.error("--out and --takes are the same file")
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

    listener, ends, size, done, broken, faults = Listener(wait), {}, [0] * len(lines), False, None, []
    sound_file, takes_file = create(a.out, a.takes)
    out = sound_file and wave.open(sound_file, "wb")
    if out:
        out.setparams((1, WIDTH, RATE, 0, "NONE", ""))
    player, blocks, playing = a.play and subprocess.Popen(shlex.split(a.play), stdin=subprocess.PIPE), queue.Queue(), None

    held = b""

    def hear(now, pcm, where):
        nonlocal playing, held
        listener.gets(now, pcm, where)
        if out and pcm is pause:
            held = pause  # the file gets it only with the sound that follows
        elif out:
            out.writeframes(held + pcm)
            held = b""
        if player:
            blocks.put(pcm)
            if not playing:
                playing = threading.Thread(target=play, args=(player, blocks, now + wait, faults), daemon=True)
                playing.start()

    try:
        for now, kind, i, what in said(response):
            # All pieces of a line come before its end, then the next line, and "done" is the last.
            if done or (what["done"] is not True if kind == "done" else i != len(ends) or i >= len(lines)):
                raise BrokenOff(f"out of order: {kind} of line {i}" if kind != "done" else "out of order: done")
            if kind == "done":
                done = True
            elif kind == "sound":
                hear(now, what, f"{'inside' if size[i] else 'before'} line {i}")
                size[i] += len(what)
            else:
                ends[i], seconds = what, size[i] / WIDTH / RATE
                if kind == "take":
                    print(f"line {i}: {lines[i]['character']}, {seconds:.1f} s, seed {what['seed']}", flush=True)
                else:
                    word = "WAS CUT" if what["error"]["code"] == "cut" else "FAILED"
                    print(f"LINE {i} {word} after {seconds:.1f} s: {what['error']['message']}", file=sys.stderr)
                if size[i] and pause and i + 1 < len(lines):
                    hear(now, pause, f"after line {i}")
    except BrokenOff as e:
        broken = e
    connection.close()
    if out:
        out.close()
        sound_file.close()
    for x in ends.values():
        if "take" in x and not frames(x["take"]):
            del x["take"]
            x["error"] = {"code": "bad_take", "message": "the server would refuse this take as previous_take"}
    if takes_file:
        takes_file.write(json.dumps([{"line": i, "seed": x["seed"], **({"redo": {"character": lines[i]["character"], "input": x["take"]["input"], "previous_take": x["take"]}}
                                       if "take" in x else {"error": x["error"]})} for i, x in sorted(ends.items())], indent=1).encode())
        takes_file.close()
    if player:
        blocks.put(None)
        if playing:
            playing.join()
        else:
            player.stdin.close()
        if status := player.wait():
            faults.append(f"the player ended with status {status}")
    print(f"longest silence: {listener.silence * 1000:.0f} ms {listener.where}".rstrip())
    missing = [i for i in range(len(lines)) if i not in ends]
    # A take says how long its line is. Less or more sound than that is not the line.
    bad = [i for i, x in sorted(ends.items()) if "error" in x or size[i] != frames(x["take"]) * FRAME * WIDTH]
    if broken or not done or missing:
        what = broken or f"{'the end' if not done else 'an end'} of the answer is missing"
        print(f"INCOMPLETE: {what}; lines without an end: {missing}", file=sys.stderr)
    if bad:
        print(f"NOT ALL LINES ARE WHOLE: {bad}", file=sys.stderr)
    if faults:
        print(f"NOT PLAYED WHOLE: {', '.join(faults)}", file=sys.stderr)
    if broken or not done or missing or bad or faults:
        sys.exit(1)


if __name__ == "__main__":
    main()
