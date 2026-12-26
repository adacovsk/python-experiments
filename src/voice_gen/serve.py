"""Review every voice and take live on one page: `pixi run voices-gallery`, then open the URL.

Grouped by voice. Each voice shows its candidate voices until one is chosen; each
line shows its text, its latest take and where it stands. Read fresh from disk on
every poll, so takes appear as they are made.

The server records what the page asks for itself (Recorder): a click queues the
work and its result shows up on the card, with no worker to start beside it. A
`voices --all` batch claims from the same queue, so the two never repeat a take.
With `--auto` it also casts every voice and records the lines of chosen voices, unattended, whenever the queue is empty
(Build.auto_step), and asks the game for a fresh plan once a day.

  POST /queue      flag a line for a new take (or un-flag it)
  POST /cast       ask for more candidate voices, or cancel one still waiting (`cancel`)
  POST /choose     approve a candidate as the voice every line is cloned from, or undo that (`n` 0)
  POST /override   use a candidate for another voice in place of that voice's own (`on`), or stop
  POST /discard    delete a candidate that is not the chosen one, nor used by another voice
  POST /review     approve (or un-approve) takes; only approved takes are exported
  POST /direction  set a line's acting direction, optionally flagging a new take
  POST /tempo      set how fast a clip or a candidate is played, or go back to its own speed (`tempo` null)
  POST /casting    rewrite a voice's casting description

Bound to 127.0.0.1 only. Keys come from the page, so only known voices and clips
are accepted: that is what keeps a crafted request from naming a path outside the
working set.
"""

from __future__ import annotations

import argparse
import functools
import json
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from build import Build
import plan as plans
from paths import OUTPUT, REPO, SPACE, token
from space import QuotaExhausted, SpaceUnavailable
from store import Queue, Store, read_json, write_json
from tempo import TEMPO_RANGE, tempo

HERE = Path(__file__).resolve().parent
LOCK = threading.Lock()
# The engine's finish reason for a take cut off at its frame budget.
TRUNCATED = "length"
# How long the recorder waits after the ZeroGPU allowance runs out before asking again,
# when ZeroGPU does not say when it resets. A refused call costs nothing.
WAIT_FOR_QUOTA = 15 * 60
# Slack past the reset ZeroGPU names, so the next ask lands after it, not on it.
QUOTA_SLACK = 60
# How long the recorder waits for a Space that did not answer, doubling up to the cap:
# a Space waking from sleep answers within minutes, one being rebuilt can take an hour.
WAIT_FOR_SPACE = 60
WAIT_FOR_SPACE_CAP = 30 * 60
# How often an idle recorder looks for new work.
POLL = 2
# How often an unattended recorder asks the game checkout for a fresh plan, so
# lines edited or added there are recorded without anyone running `voices`.
REPLAN = 24 * 3600


class Recorder(threading.Thread):
    """Makes everything flagged in the queue, in the background of the gallery.
    `status` is what the page shows about it: why nothing is being recorded, if so."""

    def __init__(self, store: Store, auto: bool):
        super().__init__(daemon=True)
        self.build = Build(store, None)
        self.auto = auto
        self.status = ""
        self.planned = time.time()

    def run(self) -> None:
        space_wait = WAIT_FOR_SPACE
        while True:
            try:
                if self.auto and time.time() - self.planned > REPLAN:
                    self.planned = time.time()
                    try:
                        plans.refresh(REPO, self.build.store.plan_path)
                    except SystemExit as failure:  # the checkout mid-change: keep the plan we have
                        self.status = f"Could not refresh the plan: {failure}"
                if not self.build.drain() and not (self.auto and self.build.auto_step()):
                    time.sleep(POLL)
                self.status = ""
                space_wait = WAIT_FOR_SPACE
            except QuotaExhausted as spent:
                wait = spent.retry_after + QUOTA_SLACK if spent.retry_after is not None else WAIT_FOR_QUOTA
                until = time.strftime("%H:%M", time.localtime(time.time() + wait))
                left = "" if spent.left is None else \
                    f" ({spent.left:g}s left as of {time.strftime('%H:%M')})"
                self.status = f"GPU allowance used up{left}; recording resumes at {until}"
                time.sleep(wait)
            except SpaceUnavailable as down:
                until = time.strftime("%H:%M", time.localtime(time.time() + space_wait))
                self.status = f"The Space is not answering ({down}); trying again at {until}"
                self.build.space = None  # reconnect: a Space back from sleep or a rebuild needs a fresh client
                time.sleep(space_wait)
                space_wait = min(space_wait * 2, WAIT_FOR_SPACE_CAP)
            except Exception as error:  # the Space unreachable, a bad token, ...: keep serving the page
                self.status = f"Recording failed: {error}"
                self.build.space = None  # reconnect next time, with a freshly read token
                time.sleep(60)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, store: Store, recorder: Recorder | None, **kwargs):
        self.store = store
        self.recorder = recorder
        super().__init__(*args, directory=str(store.out), **kwargs)

    def url(self, path: Path, mtime: int) -> str:
        # The mtime busts the browser's cache when a take is replaced in place.
        return f"/{path.relative_to(self.store.out).as_posix()}?v={mtime}"

    def candidate(self, voice: str, c: dict) -> dict:
        """A candidate as the page shows it, with its accent preview when it has one."""
        preview = c["preview"]
        name = Queue.preview(voice, c["n"])
        return {
            "n": c["n"], "url": self.url(c["wav"], c["mtime"]), "transcript": c["transcript"],
            "overrides": self.store.overridden_by(voice, c["n"]),
            "key": self.store.candidate_key(voice, c["n"]), "tempo": self.store.candidate_tempo(voice, c) or 1,
            "preview": {"url": self.url(preview["wav"], preview["mtime"]), "text": preview["text"],
                        "direction": preview["direction"], "cut_off": preview.get("finish_reason") == TRUNCATED}
            if preview else None,
            # One try each: a failure is shown with its reason, not tried again.
            "preview_error": self.store.queue.refusal(name),
        }

    def snapshot(self) -> dict:
        plan = self.store.plan()
        chosen = read_json(self.store.out / "chosen.json")
        voices = []
        for voice in sorted(plan.voices):
            reference = self.store.reference(voice)
            parts = plan.voices[voice]
            voices.append({
                "voice": voice, "profile": parts["profile"], "ancestry": parts["ancestry"], "sex": parts["sex"],
                "description": self.store.description(voice),
                "cast": reference is not None,
                "in_game": plan.voices[voice].get("reference") is not None,
                "chosen": chosen.get(voice),
                "override": {"voice": o["source"], "n": o["n"]} if (o := self.store.override(voice)) else None,
                "flag": self.store.queue.state(Queue.cast(voice)),
                "refusal": self.store.queue.refusal(Queue.cast(voice)),
                "previewed": bool(parts.get("casting_transcript") and parts.get("accent_direction")),
                "candidates": [self.candidate(voice, c) for c in self.store.candidates(voice)],
            })
        clips = []
        # Read once: per clip it would be a file read or a directory glob for each of
        # thousands of clips.
        directions = read_json(self.store.out / "directions.json")
        flags = self.store.queue.states()
        tempos = read_json(self.store.out / "tempos.json")
        voice_tempo = functools.cache(self.store.voice_tempo)
        for clip in sorted(plan.clips.values(), key=lambda c: c.order):
            take = self.store.take(clip.key)
            clips.append({
                "key": clip.key, "voice": clip.voice, "line_id": clip.line_id, "text": clip.text, "scope": clip.scope,
                "roles": clip.roles, "state": (state := self.store.state(clip, flags)), "direction": directions.get(clip.key, ""),
                "refusal": self.store.queue.refusal(Queue.take(clip.key)) if state == "refused" else "",
                "url": self.url(take["wav"], take["mtime"]) if take else None,
                "tempo": (tempos.get(clip.key) or voice_tempo(clip.voice) or tempo(take["wav"], clip.text)) if take else 1,
                "cut_off": bool(take and take.get("finish_reason") == TRUNCATED),
            })
        recorder = self.recorder.status if self.recorder else \
            "Not recording: set VOICE_GEN_SPACE, log in with `hf auth login`, and restart the gallery."
        return {"model": plan.model, "voices": voices, "clips": clips, "recorder": recorder}

    def send_json(self, data: object, status: int = 200) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/gallery.html"):
            body = (HERE / "gallery.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/state.json":
            self.send_json(self.snapshot())
        elif path.startswith(("/cast/", "/takes/")) and path.endswith(".wav"):
            super().do_GET()
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        route = {"/queue": self.post_queue, "/cast": self.post_cast, "/choose": self.post_choose,
                 "/review": self.post_review, "/discard": self.post_discard, "/override": self.post_override, "/direction": self.post_direction, "/tempo": self.post_tempo, "/casting": self.post_casting}
        handler = route.get(self.path.split("?", 1)[0])
        if handler is None:
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 2) or b"{}")
        plan = self.store.plan()
        voice, key = str(body.get("voice", "")), str(body.get("key", ""))
        if (voice and voice not in plan.voices) or (key and key not in plan.clips):
            self.send_error(400, "unknown voice or clip")
            return
        with LOCK:
            handler(body, voice, key)

    def post_queue(self, body: dict, _voice: str, key: str) -> None:
        if body.get("queued", True):
            self.store.queue.flag(Queue.take(key))
        else:
            self.store.queue.unflag(Queue.take(key))
        self.send_json({})

    def post_cast(self, body: dict, voice: str, _key: str) -> None:
        name = Queue.cast(voice)
        if body.get("cancel"):
            # Only a candidate still waiting: one being cast is already spending GPU time.
            if self.store.queue.state(name) == "rendering":
                self.send_error(409, "already being cast; delete the candidate once it arrives")
                return
            self.store.queue.unflag(name)
        else:
            self.store.queue.flag(name, {"count": max(1, min(5, int(body.get("count", 1))))})
        self.send_json({})

    def post_choose(self, body: dict, voice: str, _key: str) -> None:
        n = int(body.get("n", 0))
        chosen = read_json(self.store.out / "chosen.json")
        if n == 0:
            # Undo a choice: no lines are cloned from this voice until one is chosen again
            # (the game's own voice, if it has one, is used meanwhile).
            chosen.pop(voice, None)
            write_json(self.store.out / "chosen.json", chosen)
            self.send_json({})
            return
        if not any(c["n"] == n for c in self.store.candidates(voice)):
            self.send_error(400, "no such candidate")
            return
        chosen[voice] = n
        write_json(self.store.out / "chosen.json", chosen)
        self.send_json({})

    def post_override(self, body: dict, voice: str, _key: str) -> None:
        """`voice`'s candidate `n` used for `target` in place of `target`'s own (`on`), or not.
        Every line of `target` is then cloned from it, so its takes from before go stale."""
        plan = self.store.plan()
        target, n = str(body.get("target", "")), int(body.get("n", 0))
        if target not in plan.voices or target == voice:
            self.send_error(400, "unknown voice to override")
            return
        if not any(c["n"] == n for c in self.store.candidates(voice)):
            self.send_error(400, "no such candidate")
            return
        overrides = read_json(self.store.out / "overrides.json")
        if body.get("on"):
            overrides[target] = {"voice": voice, "n": n}
        elif overrides.get(target) == {"voice": voice, "n": n}:
            overrides.pop(target)
        write_json(self.store.out / "overrides.json", overrides)
        self.send_json({})

    def post_discard(self, body: dict, voice: str, _key: str) -> None:
        n = int(body.get("n", 0))
        if (self.store.out / "cast" / voice / "discarded" / f"{n}.wav").exists():
            # Already gone: a page that had not redrawn yet showed it twice.
            self.send_json({})
            return
        if not any(c["n"] == n for c in self.store.candidates(voice)):
            self.send_error(400, "no such candidate")
            return
        if read_json(self.store.out / "chosen.json").get(voice) == n:
            self.send_error(400, "that candidate is the chosen voice; choose another first")
            return
        if used := self.store.overridden_by(voice, n):
            self.send_error(400, f"that candidate is used by {', '.join(used)}; untick those first")
            return
        self.store.discard_candidate(voice, n)
        self.send_json({})

    def post_review(self, body: dict, _voice: str, _key: str) -> None:
        plan = self.store.plan()
        keys = [str(k) for k in body.get("keys", [])]
        if not keys or any(k not in plan.clips for k in keys):
            self.send_error(400, "unknown clip")
            return
        marks = read_json(self.store.out / "reviewed.json")
        for k in keys:
            take = self.store.take(k)
            if body.get("approved") and take:
                marks[k] = take["mtime"]
            else:
                marks.pop(k, None)
        write_json(self.store.out / "reviewed.json", marks)
        self.send_json({})

    def post_direction(self, body: dict, _voice: str, key: str) -> None:
        text = " ".join(str(body.get("text", "")).split())
        if any(c in text for c in "[]<>|"):
            self.send_error(400, "a direction may not contain [ ] < > or |")
            return
        directions = read_json(self.store.out / "directions.json")
        if text:
            directions[key] = text
        else:
            directions.pop(key, None)
        write_json(self.store.out / "directions.json", directions)
        if body.get("regenerate"):
            self.store.queue.flag(Queue.take(key))
        self.send_json({})

    def post_tempo(self, body: dict, voice: str, key: str) -> None:
        if voice:
            n = int(body.get("n", 0))
            if not any(c["n"] == n for c in self.store.candidates(voice)):
                self.send_error(400, "no such candidate")
                return
            key = self.store.candidate_key(voice, n)
        if not key:
            self.send_error(400, "name a clip or a candidate")
            return
        factor = body.get("tempo")
        if factor is not None:
            factor = round(float(factor), 2)
            if not TEMPO_RANGE[0] <= factor <= TEMPO_RANGE[1]:
                self.send_error(400, f"a speed is from {TEMPO_RANGE[0]} to {TEMPO_RANGE[1]}")
                return
        self.store.set_tempo(key, factor)
        self.send_json({})

    def post_casting(self, body: dict, voice: str, _key: str) -> None:
        text = " ".join(str(body.get("text", "")).split())
        casting = read_json(self.store.out / "casting.json")
        if text:
            casting[voice] = text
        else:
            casting.pop(voice, None)
        write_json(self.store.out / "casting.json", casting)
        self.send_json({})

    def log_message(self, *_: object) -> None:
        pass  # one line per poll is noise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--auto", action="store_true",
                        help="when nothing is queued, cast every voice and record the lines of chosen ones")
    args = parser.parse_args()
    store = Store(args.out)
    if not store.plan_path.exists():
        raise SystemExit("No plan yet: run `pixi run voices --report` once to fetch one from the game.")
    recorder = Recorder(store, args.auto) if SPACE and token() else None
    if recorder:
        recorder.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), functools.partial(Handler, store=store, recorder=recorder))
    print(f"Live gallery: http://127.0.0.1:{args.port}/  (Ctrl+C to stop)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
