#!/usr/bin/env python3
"""play_scene.py against a small stand-in for the server. Standard library only, no model and no GPU.

  python3 -m unittest crates/drama3/scripts/test_play_scene.py
"""
import base64, http.server, json, os, pathlib, shlex, signal, subprocess, sys, tempfile, threading, time, unittest, wave

SCRIPT = pathlib.Path(__file__).with_name("play_scene.py")
sys.path.insert(0, str(SCRIPT.parent))
import play_scene

TENTH = 4410 * 2  # bytes of 0.1 s
ONE, TWO = b"\1\0" * 4096, b"\2\0" * 4096  # two frames each


def take(frames):
    return {"input": "One", "codes": [[1] * frames] * 10}


def sound(i, pcm):
    return {"line": i, "audio": base64.b64encode(pcm).decode()}


def end(i, frames=2, **more):
    return {"line": i, "seed": 2**64 - 1 - i, **(more or {"take": take(frames)})}


WHOLE = [sound(0, ONE), sound(0, TWO), end(0, 4), sound(1, TWO), end(1), {"done": True}]


class Answer(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_POST(self):
        s = self.server
        s.asked = self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(s.status)
        if s.status != 200:
            body = json.dumps({"error": {"code": "busy", "message": "too few places"}}).encode()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        self.send_header("x-fuego-play-after-ms", "250")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for x in s.says:
            if isinstance(x, float):
                time.sleep(x)
                continue
            data = x if isinstance(x, bytes) else json.dumps(x).encode() + b"\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        if s.says[-1] == {"done": True} and s.ends:
            self.wfile.write(b"0\r\n\r\n")
        self.close_connection = True


class PlayScene(unittest.TestCase):
    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answer)
        self.server.status, self.server.says, self.server.ends = 200, WHOLE, True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = pathlib.Path(folder.name)
        (self.dir / "a.wav").write_bytes(b"a clip")
        (self.dir / "scene.json").write_text(json.dumps({"characters": [{"name": "A", "references": [{"file": "a.wav", "text": "Words."}]}],
                                                         "lines": [{"character": "A", "input": "One"}, {"character": "A", "input": "Two"}]}))

    def run_script(self, says=WHOLE, *more):
        self.server.says = says
        return subprocess.run([sys.executable, SCRIPT, self.dir / "scene.json", "--url", f"http://127.0.0.1:{self.server.server_port}", *more],
                              capture_output=True, text=True, timeout=60)

    def written(self):
        with wave.open(str(self.dir / "out.wav")) as w:
            self.assertEqual(w.getparams()[:3], (1, 2, 44100))
            return w.readframes(w.getnframes())

    def test_a_whole_scene_is_written_played_and_can_be_redone(self):
        copy = shlex.join([sys.executable, "-c", "import sys; open(sys.argv[1], 'wb').write(sys.stdin.buffer.read())", str(self.dir / "played")])
        r = self.run_script(WHOLE, "--out", self.dir / "out.wav", "--takes", self.dir / "takes.json", "--play", copy, "--pause-ms", "100")
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        self.assertEqual(self.written(), ONE + TWO + bytes(TENTH) + TWO)
        self.assertEqual((self.dir / "played").read_bytes(), self.written())
        path, body = self.server.asked
        self.assertEqual((path, body["return"]), ("/v1/experimental/drama3/scenes", "stream"))
        self.assertEqual(body["characters"][0]["references"], [{"text": "Words.", "data": base64.b64encode(b"a clip").decode()}])
        takes = json.loads((self.dir / "takes.json").read_text())
        self.assertEqual(takes[0], {"line": 0, "seed": 2**64 - 1, "redo": {"character": "A", "input": "One", "previous_take": take(4)}})
        self.assertIn("is there already", self.run_script(WHOLE, "--takes", self.dir / "takes.json").stderr)

    def test_a_cut_and_a_failed_line_are_named(self):
        says = [sound(0, ONE), end(0, error={"code": "cut", "message": "at its limit"}), end(1, error={"code": "engine_error", "message": "no luck"}), {"done": True}]
        r = self.run_script(says, "--takes", self.dir / "takes.json")
        self.assertEqual(r.returncode, 1)
        for words in ("LINE 0 WAS CUT after 0.1 s: at its limit", "LINE 1 FAILED after 0.0 s: no luck", "NOT ALL LINES ARE WHOLE: [0, 1]"):
            self.assertIn(words, r.stderr)
        self.assertEqual([sorted(x) for x in json.loads((self.dir / "takes.json").read_text())], [["error", "line", "seed"]] * 2)

    def test_an_answer_that_breaks_off_is_incomplete(self):
        half = json.dumps(WHOLE[3]).encode()[:50]
        for says, missing in ((WHOLE[:-1], "[]"), (WHOLE[:3], "[1]"), (WHOLE[:3] + [half], "[1]"), ([WHOLE[0], WHOLE[2], WHOLE[-1]], "[1]")):
            with self.subTest(says=len(says)):
                r = self.run_script(says, "--out", self.dir / "out.wav")
                self.assertEqual(r.returncode, 1)
                self.assertIn("INCOMPLETE", r.stderr)
                self.assertIn(f"lines without an end: {missing}", r.stderr)
                self.assertTrue(self.written().startswith(ONE), "what came is kept")
                (self.dir / "out.wav").unlink()

    def test_an_answer_without_the_end_of_its_body_is_incomplete(self):
        self.server.ends = False
        r = self.run_script(WHOLE, "--out", self.dir / "out.wav", "--takes", self.dir / "takes.json", "--pause-ms", "0")
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("INCOMPLETE", r.stderr)
        self.assertEqual(self.written(), ONE + TWO + TWO, "what came is kept")
        self.assertEqual(len(json.loads((self.dir / "takes.json").read_text())), 2)

    def test_a_line_whose_sound_does_not_fit_its_take_is_not_whole(self):
        for what, says in (("no sound", WHOLE[2:]), ("half of it", WHOLE[1:]), ("too much", WHOLE[:1] + WHOLE)):
            with self.subTest(what):
                r = self.run_script(says)
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertIn("NOT ALL LINES ARE WHOLE: [0]", r.stderr)

    def test_a_take_that_the_server_would_refuse_gets_no_redo(self):
        good = take(4)["codes"]
        for what, codes in (("a short second codebook", [good[0], good[1][:3], *good[2:]]), ("nine codebooks", good[:9]), ("eleven", good + good[:1]),
                            ("a value too large", [*good[:9], [1, 1, 1, 4096]]), ("a value below 0", [*good[:9], [-1, 1, 1, 1]]),
                            ("no whole number", [*good[:9], [1, 1, 1, 1.5]]), ("true", [*good[:9], [1, 1, 1, True]]), ("no list", [*good[:9], "1111"]), ("nothing", None)):
            with self.subTest(what):
                says = WHOLE[:2] + [end(0, take={"input": "One", "codes": codes})] + WHOLE[3:]
                r = self.run_script(says, "--takes", self.dir / "takes.json")
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertIn("NOT ALL LINES ARE WHOLE: [0]", r.stderr)
                takes = json.loads((self.dir / "takes.json").read_text())
                self.assertEqual([sorted(x) for x in takes], [["error", "line", "seed"], ["line", "redo", "seed"]])
                (self.dir / "takes.json").unlink()
        # No frame and no sound: the lengths agree, and it is no take all the same.
        r = self.run_script([end(0, 0), *WHOLE[3:]])
        self.assertTrue(r.returncode == 1 and "NOT ALL LINES ARE WHOLE: [0]" in r.stderr, r.stderr)

    def test_what_is_no_answer_of_the_server_is_incomplete(self):
        for what in (b"no JSON\n", b"\xff\n", b"[]\n", b"{}\n", b'{"audio": "AAAA"}\n', b'{"line": 1, "audio": "A"}\n', b'{"line": 1, "audio": "AA!AAA=="}\n', b'{"line": 1, "take": {}}\n',
                     b'{"line": 1, "seed": 1, "error": "no"}\n'):
            with self.subTest(what):
                r = self.run_script(WHOLE[:3] + [what] + WHOLE[3:], "--out", self.dir / "out.wav", "--pause-ms", "100")
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertRegex(r.stderr, r"^INCOMPLETE: .*; lines without an end: \[1\]\n$")
                self.assertEqual(self.written(), ONE + TWO, "no pause for a line that did not come")
                (self.dir / "out.wav").unlink()

    def test_an_answer_out_of_its_order_is_broken(self):
        cut, done = end(0, error={"code": "cut", "message": "at its limit"}), WHOLE[-1]
        for what, says in (("a second end", [WHOLE[0], cut, *WHOLE[1:]]), ("a second end at once", WHOLE[:3] + WHOLE[2:]), ("sound after the end", WHOLE[:3] + WHOLE[:1] + WHOLE[3:]), ("a line too early", WHOLE[3:5] + WHOLE[:3] + [done]),
                           ("sound of the next line before the end", WHOLE[:2] + [WHOLE[3], WHOLE[2], WHOLE[4], done]), ("a line that was not asked for", WHOLE[:-1] + [sound(2, ONE), done]),
                           ("sound after done", WHOLE + [WHOLE[3], done]), ("done twice", WHOLE + [done]), ("done that is not true", WHOLE[:-1] + [{"done": False}, done])):
            with self.subTest(what):
                r = self.run_script(says)
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertIn("INCOMPLETE: out of order", r.stderr)

    def test_no_file_is_written_over(self):
        (self.dir / "link").symlink_to(self.dir)
        for takes in (self.dir / "out.wav", self.dir / "link" / "out.wav"):
            r = self.run_script(WHOLE, "--out", self.dir / "out.wav", "--takes", takes)
            self.assertTrue(r.returncode == 2 and "the same file" in r.stderr, r.stderr)
            self.assertFalse((self.dir / "out.wav").exists())
        # A file that comes after the options were checked, here because the scene is a pipe that is filled only then.
        for option, name in (("--out", "out.wav"), ("--takes", "takes.json")):
            with self.subTest(option):
                other = "--takes" if option == "--out" else "--out"
                os.mkfifo(self.dir / "pipe")
                p = subprocess.Popen([sys.executable, SCRIPT, self.dir / "pipe", "--url", f"http://127.0.0.1:{self.server.server_port}", option, self.dir / name,
                                      other, self.dir / "other"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                self.addCleanup(p.kill)
                with open(self.dir / "pipe", "w") as pipe:  # opens once the script reads, after its checks
                    (self.dir / name).write_text("of somebody else")
                    pipe.write((self.dir / "scene.json").read_text())
                error = p.communicate(timeout=60)[1]
                self.assertTrue(p.returncode == 1 and "cannot create" in error, error)
                self.assertEqual((self.dir / name).read_text(), "of somebody else")
                self.assertFalse((self.dir / "other").exists(), "nothing is left behind")
                (self.dir / "pipe").unlink()
                (self.dir / name).unlink()

    def test_a_player_that_fails_or_ends_early_is_an_error(self):
        long = [sound(0, bytes(4096 * 100)), end(0, 100)] + WHOLE[3:]  # more than a pipe holds
        for what, says, code in (("fails at once", WHOLE, "raise SystemExit(3)"), ("fails at the end", WHOLE, "sys.stdin.buffer.read(); raise SystemExit(3)"),
                                 ("ends at once", WHOLE[:-1] + [2.0, WHOLE[-1]], "pass"), ("ends in the middle", long, "sys.stdin.buffer.read(1000)")):
            with self.subTest(what):
                r = self.run_script(says, "--out", self.dir / "out.wav", "--play", shlex.join([sys.executable, "-c", "import sys; " + code]), "--pause-ms", "0")
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertIn("NOT PLAYED WHOLE", r.stderr)
                self.assertTrue(self.written().endswith(ONE + TWO + TWO if says is not long else TWO), "the file is whole")
                (self.dir / "out.wav").unlink()

    def test_a_refused_scene_a_missing_player_and_an_address_with_tls(self):
        self.server.status = 503
        r = self.run_script()
        self.assertTrue(r.returncode == 1 and "REFUSED: 503" in r.stderr and "too few places" in r.stderr, r.stderr)
        r = self.run_script(WHOLE, "--play", "no-such-player")
        self.assertTrue(r.returncode == 2 and "no such player here" in r.stderr, r.stderr)
        r = self.run_script(WHOLE, "--url", "https://127.0.0.1:1")
        self.assertTrue(r.returncode == 2 and "must begin with http://" in r.stderr, r.stderr)

    def test_ctrl_c_ends_it_while_it_plays(self):
        self.server.says = [sound(0, ONE), 20.0, {"done": True}]
        # A shell can start a test with SIGINT ignored, and a child would inherit that.
        p = subprocess.Popen([sys.executable, SCRIPT, self.dir / "scene.json", "--url", f"http://127.0.0.1:{self.server.server_port}", "--play", "cat"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.assertEqual(p.stdout.read(1), ONE[:1], "it plays")
        p.send_signal(signal.SIGINT)
        self.assertNotEqual(p.wait(10), 0)

    def test_a_late_piece_is_reported(self):
        r = self.run_script(WHOLE[:3] + [1.5] + WHOLE[3:], "--pause-ms", "0")
        self.assertRegex(r.stdout.splitlines()[-1], r"^longest silence: [1-9]\d* ms before line 1$")

    def test_the_longest_silence(self):
        heard = play_scene.Listener(0.25)
        for now, where in ((10, "a"), (10.35, "b"), (10.5, "c"), (10.6, "d"), (10.9, "e")):
            heard.gets(now, bytes(TENTH), where)
        # Played from 10.25 on: a to 10.35, b to 10.45, c late by 0.05 to 10.6, d to 10.7, e late by 0.2.
        self.assertAlmostEqual(heard.silence, 0.2)
        self.assertEqual(heard.where, "e")
        heard.gets(10.9, bytes(TENTH), "f")
        self.assertEqual(heard.where, "e")


if __name__ == "__main__":
    unittest.main()
