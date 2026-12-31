"""Voice the dialogue of a bevy-rpg checkout with Fish Audio Drama 3, for review in the live gallery.

    pixi run voices --report                          # what is cast, recorded, reviewed, in the game
    pixi run voices --cast 'soldier.dwarf.*'          # one candidate for each matching voice
    pixi run voices --sample 10                       # a spread of lines across the cast voices
    pixi run voices --voice '*.dwarf.*' --all         # every line still to record in matching voices
    pixi run voices --all                             # every line still to record (resumable)
    pixi run voices --export                          # hand approved takes to the game's `voice-takes ingest`

The game decides what is recorded: its `voice-takes plan` lists one clip per (voice,
line), and this build asks for it afresh on every run (plan.py). A voice is
`<profile>.<ancestry>.<sex>`, so `--cast` and `--voice` take shell-style patterns
over those keys. Each voice is
**cast** once, by approving one of its design-mode candidates in the gallery; every
line in that voice is then **cloned** from it, so a character keeps one voice. A
take is made by the private Drama 3 Space (space.py) on the account's ZeroGPU
allowance; when that runs out the batch stops, and the same command resumes later.
A redo asked for in the gallery is made by the gallery itself (serve.py); a batch
running meanwhile serves those first, from the same queue.

Nothing reaches the game but approved takes, and only through `--export`, which
packs them in the game's export layout and runs its ingest. The game's ledger keeps
their provenance; this working set is a scratchpad.
"""

from __future__ import annotations

import argparse
import array
import math
import fnmatch
import hashlib
import io
import json
import subprocess
import sys
import time
import wave
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import plan as plans
from paths import OUTPUT, REPO, SPACE, pixi, token
from space import QuotaExhausted, Space, SpaceUnavailable, TakeFailed
from store import TEMPERATURE, TOP_P, Queue, Store, read_json, write_atomically, write_json
from tempo import stretch

# Candidate voices made per `--cast` voice, to choose between in the gallery.
CANDIDATES = 1
# What an accent preview speaks: the English of the game's casting line, which every
# ancestry with a language gives in its own words (`casting_line` in the game's
# voice_profiles.json), so a candidate and its preview say the same thing.
CASTING_LINE_ENGLISH = ("Well met, traveller. The roads are quiet today, but keep your wits about you; "
                        "not everything out there is friendly.")
# Every take is levelled to speech loudness as it is saved. Design mode returns
# voices anywhere from about -20 to -40 dBFS, and a clone keeps its reference's
# level, so one quiet reference would make every line of that voice quiet. A plain
# gain, capped so the loudest sample stays below the peak: no compression.
TARGET_RMS_DBFS = -20.0
PEAK_CEILING_DBFS = -1.0


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def level(wav_bytes: bytes) -> bytes:
    """`wav_bytes` (16-bit PCM) raised or lowered to TARGET_RMS_DBFS, its peak kept under PEAK_CEILING_DBFS."""
    with wave.open(io.BytesIO(wav_bytes)) as handle:
        params = handle.getparams()
        samples = array.array("h", handle.readframes(handle.getnframes()))
    if params.sampwidth != 2 or not samples:
        return wav_bytes
    if sys.byteorder == "big":
        samples.byteswap()
    peak = max(abs(v) for v in samples) / 32768
    rms = math.sqrt(sum(v * v for v in samples) / len(samples)) / 32768
    if rms == 0:
        return wav_bytes
    gain = min(10 ** (TARGET_RMS_DBFS / 20) / rms, 10 ** (PEAK_CEILING_DBFS / 20) / peak)
    levelled = array.array("h", (max(-32768, min(32767, round(v * gain))) for v in samples))
    if sys.byteorder == "big":
        levelled.byteswap()
    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setparams(params)
        handle.writeframes(levelled.tobytes())
    return out.getvalue()


def pcm_sha256(wav_bytes: bytes) -> str:
    with wave.open(io.BytesIO(wav_bytes)) as handle:
        return hashlib.sha256(handle.readframes(handle.getnframes())).hexdigest()


class Build:
    def __init__(self, store: Store, space: Space | None):
        self.store = store
        self.space = space
        # Unattended work alternates between casting and recording (auto_step).
        self.casting_turn = False

    def need_space(self) -> Space:
        if self.space is None:
            self.space = Space(SPACE, token())
        return self.space

    def check_model(self, info: dict) -> None:
        pinned = self.store.plan().model
        if info["model"] != pinned:
            raise SystemExit(f"The Space runs {info['model']}, the game pins {pinned}; takes would be refused at ingest.")

    def english_line(self, voice: str) -> str:
        """The voice's longest line, generic if it has any: what a candidate speaks when the
        game gives no casting line."""
        clips = [c for c in self.store.plan().clips.values() if c.voice == voice]
        return max(clips, key=lambda c: (c.scope == plans.GENERIC, len(c.text))).text if clips else ""

    def accent(self, voice: str) -> str:
        """The direction every line in `voice` is cloned with ("speaking with a thick Persian accent")."""
        return self.store.plan().voices[voice].get("accent_direction", "")

    def previewed(self, voice: str) -> bool:
        """Whether candidates of `voice` get an accent preview: they are cast speaking the
        accent's own language, so the candidate alone carries no English and no accent."""
        parts = self.store.plan().voices[voice]
        return bool(parts.get("casting_transcript") and parts.get("accent_direction"))

    def cast(self, voice: str) -> bool:
        """One more candidate voice for `voice`, then its English. Every candidate still
        waiting on its English gets it first, so none is cast while another is unheard."""
        self.finish_previews()
        if self.store.override(voice):
            return False
        n = self.candidate(voice)
        if self.previewed(voice):
            self.try_preview(voice, n)
        return True

    def candidate(self, voice: str) -> int:
        """Cast one candidate voice for `voice` and return its number. It speaks the plan's
        casting line, which is in the accent's own language when the game gives one, else the
        voice's longest line, generic if any. A candidate cast in another language is judged by
        its preview: an English line cloned from it with the accent direction, as every take in
        that voice will be."""
        current = self.store.plan()
        transcript = current.voices[voice].get("casting_transcript", "") or self.english_line(voice)
        description = self.store.description(voice)
        audio, info = self.need_space().cast(description, transcript, TEMPERATURE, TOP_P)
        self.check_model(info)
        audio = level(audio)
        n = self.store.next_candidate(voice)
        base = self.store.out / "cast" / voice / str(n)
        write_json(base.with_suffix(".json"), {
            "voice_key": voice, "transcript": transcript, "casting_description": description,
            "origin": "designed", "sampling": info["sampling"], "model": info["model"],
            "generated_at": now(), "pcm_sha256": pcm_sha256(audio),
        })
        write_atomically(base.with_suffix(".wav"), audio)
        return n

    def try_preview(self, voice: str, n: int) -> None:
        """Candidate `n`'s preview, given one try: a failure is recorded on the candidate, shown
        in the gallery and not tried again. An allowance that runs out, or a Space that does not
        answer, is no try: nothing was made, so it raises and the preview is made next time."""
        try:
            self.preview(voice, n)
        except TakeFailed as failure:
            self.store.queue.mark_refused(Queue.preview(voice, n), str(failure))

    def preview(self, voice: str, n: int) -> bool:
        """The accent preview of candidate `n`: the casting line in English, cloned from the
        candidate with the accent direction. False when there is no such candidate."""
        candidate = next((c for c in self.store.candidates(voice) if c["n"] == n), None)
        text = CASTING_LINE_ENGLISH
        if candidate is None:
            return False
        direction = self.accent(voice)
        audio, info = self.need_space().clone(candidate["wav"], candidate["transcript"], text, direction,
                                              TEMPERATURE, TOP_P)
        self.check_model(info)
        self.store.save_preview(voice, n, level(audio), {
            "voice_key": voice, "candidate": n, "text": text, "direction": direction,
            "sampling": info["sampling"], "model": info["model"], "reference_pcm_sha256": candidate["pcm_sha256"],
            "generated_at": now(), "frames": info.get("frames"), "finish_reason": info.get("finish_reason"),
        })
        return True

    def record(self, clip: plans.Clip) -> bool:
        """A take of `clip`, cloned from its voice's reference. False when the voice is not cast."""
        reference = self.store.reference(clip.voice)
        if reference is None:
            return False
        # The voice's accent first ("speaking with a thick Persian accent"): cloning
        # carries an accent only faintly without it. Then the line's own direction.
        direction = ", ".join(part for part in (self.accent(clip.voice), self.store.direction(clip.key)) if part)
        audio, info = self.need_space().clone(reference["wav"], reference["transcript"], clip.text, direction,
                                              TEMPERATURE, TOP_P)
        self.check_model(info)
        audio = level(audio)
        self.store.save_take(clip.key, audio, {
            "voice_key": clip.voice, "line_id": clip.line_id, "text_sha256": clip.text_sha256,
            "direction": direction, "sampling": info["sampling"], "model": info["model"],
            "reference_pcm_sha256": reference["pcm_sha256"], "generated_at": now(),
            "frames": info.get("frames"), "finish_reason": info.get("finish_reason"),
        })
        return True

    def missing_previews(self, flags: dict[str, str] | None = None):
        """(voice, n) of every candidate that should have an accent preview and has none,
        apart from ones whose preview failed."""
        flags = self.store.queue.states() if flags is None else flags
        for voice in sorted(self.store.plan().voices):
            if self.store.override(voice):
                continue
            if self.previewed(voice):
                for c in self.store.candidates(voice):
                    if self.store.preview(voice, c["n"]) is None and flags.get(Queue.preview(voice, c["n"])) != "refused":
                        yield voice, c["n"]

    def finish_previews(self) -> int:
        """Make every missing accent preview, before any new candidate. Returns how many were tried."""
        missing = list(self.missing_previews())
        for voice, n in missing:
            self.try_preview(voice, n)
            print(f"preview {voice}: candidate {n}", flush=True)
        return len(missing)

    def auto_step(self) -> bool:
        """One step of voicing everything unattended, or False when nothing is left.

        Every candidate cast in another language gets its accent preview first, so
        none waits without its English while the next is cast. Every voice without a
        candidate gets one, unless it uses another voice's candidate. Choosing a voice
        stays a person's call in the gallery: only a voice someone has chosen (or set
        to use another's candidate) has its missing or stale lines recorded, generic
        lines first, a whole voice at a time. With both kinds of work waiting
        it alternates, so a voice just chosen starts recording before every other
        voice has its candidate. Something that fails is marked refused and skipped,
        as a flag would be."""
        store = self.store.reading()
        current = store.plan()
        flags = store.queue.states()
        cast = next((v for v in sorted(current.voices)
                     if not store.candidates(v) and not store.override(v)
                     and flags.get(Queue.cast(v)) != "refused"), None)
        preview = next(self.missing_previews(flags), None)
        take = next((c for c in sorted(current.clips.values(), key=lambda c: c.order)
                     if store.reference(c.voice) is not None
                     and store.state(c, flags) in ("missing", "stale")), None)
        self.casting_turn = not self.casting_turn
        if preview:
            # Before anything else: a candidate is judged by its English, so none is left
            # without it while the next is cast (the allowance can run out between the two).
            try:
                self.preview(*preview)
            except TakeFailed as failure:
                self.store.queue.mark_refused(Queue.preview(*preview), str(failure))
            return True
        if cast and (self.casting_turn or take is None):
            try:
                self.cast(cast)
            except TakeFailed as failure:
                self.store.queue.mark_refused(Queue.cast(cast), str(failure))
            return True
        if take:
            try:
                self.record(take)
            except TakeFailed as failure:
                self.store.queue.mark_refused(Queue.take(take.key), str(failure))
            return True
        return False

    def drain(self) -> int:
        """Make everything flagged in the gallery, after any English a candidate is still
        waiting on. Returns how many flags and previews were handled."""
        handled = self.finish_previews()
        current = self.store.plan()
        for name in self.store.queue.flagged():
            claim = self.store.queue.claim(name)
            if claim is None:
                continue
            claimed, request = claim
            kind, _, rest = name.partition("~")
            try:
                if kind == "cast" and rest in current.voices and self.store.override(rest):
                    self.store.queue.done(claimed)
                    continue
                if kind == "cast" and rest in current.voices:
                    # Counted down as each candidate lands, so a flag put back when the
                    # allowance runs out (or the Space stops answering) before that
                    # candidate's English asks only for the candidates not yet cast.
                    remaining = int(request.get("count", 1))
                    while remaining:
                        self.finish_previews()
                        n = self.candidate(rest)
                        remaining -= 1
                        claimed.write_text(json.dumps({**request, "count": remaining}))
                        if self.previewed(rest):
                            self.try_preview(rest, n)
                elif kind == "take" and (clip := current.clips.get(rest.replace("~", "/", 1))):
                    if not self.record(clip):
                        self.store.queue.refuse(claimed, name, f"cast {clip.voice} first")
                        continue
                self.store.queue.done(claimed)
            except (QuotaExhausted, SpaceUnavailable):
                if kind == "cast" and json.loads(claimed.read_text() or "{}").get("count", 1) < 1:
                    self.store.queue.done(claimed)  # every candidate asked for is cast; its English comes first next time
                else:
                    self.store.queue.release(claimed, name)
                raise
            except TakeFailed as failure:
                self.store.queue.refuse(claimed, name, str(failure))
            handled += 1
        return handled


def report(store: Store) -> None:
    """One line per voice anyone has touched, then the totals: most of the few hundred
    voices are untouched at any time, and listing them buries the ones in progress."""
    current = store.plan()
    states: dict[str, dict[str, int]] = {}
    totals: dict[str, int] = {}
    flags = store.queue.states()
    for clip in current.clips.values():
        counts = states.setdefault(clip.voice, {})
        state = store.state(clip, flags)
        counts[state] = counts.get(state, 0) + 1
        totals[state] = totals.get(state, 0) + 1
    untouched = 0
    for voice in sorted(current.voices):
        candidates = len(store.candidates(voice))
        counts = states.get(voice, {})
        if not (store.reference(voice) or candidates or set(counts) - {"missing"}):
            untouched += 1
            continue
        cast = "cast" if store.reference(voice) else f"not cast ({candidates} candidate(s))"
        print(f"{voice} ({cast}): " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
    print(f"{untouched} of {len(current.voices)} voice(s) untouched.")
    print(f"{len(current.clips)} clip(s): " + ", ".join(f"{n} {s}" for s, n in sorted(totals.items()))
          + f"; model {current.model['repo']}@{current.model['revision'][:10]}")


def matching(patterns: list[str], voices: dict) -> list[str]:
    """The voices matching any of `patterns` (`soldier.*.female`); a pattern matching none is an error."""
    found: list[str] = []
    for pattern in patterns:
        hits = fnmatch.filter(sorted(voices), pattern)
        if not hits:
            raise SystemExit(f"no voice matches {pattern!r}; voices are <profile>.<ancestry>.<sex>, "
                             f"e.g. {next(iter(sorted(voices)), '')}")
        found += [v for v in hits if v not in found]
    return found


def export(store: Store, repo: Path) -> None:
    """Pack approved takes (and newly approved voices) in the game's export layout and ingest them."""
    current = store.plan()
    references, takes, audio = {}, {}, {}
    recast = False
    for voice in sorted(current.voices):
        reference = store.reference(voice)
        if reference and reference["record"]:
            references[voice] = reference["record"]
            audio[f"references/{voice}.wav"] = reference["wav"].read_bytes()
            recast |= current.voices[voice].get("reference") is not None
    stamps = {}
    flags = store.queue.states()
    for clip in current.clips.values():
        if store.state(clip, flags) == "approved":
            take = store.take(clip.key)
            takes[clip.key] = {k: v for k, v in take.items() if k not in ("wav", "mtime")}
            takes[clip.key]["tempo"] = factor = store.take_tempo(clip, take)
            audio[f"audio/{clip.voice}/{clip.line_id}.wav"] = level(stretch(take["wav"].read_bytes(), factor))
            stamps[clip.key] = take["mtime"]
    if not references and not takes:
        print("Nothing approved that the game does not already have.")
        return
    package = store.out / "exports" / f"voice-takes-{time.strftime('%Y%m%dT%H%M%S')}.zip"
    package.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("takes.json", json.dumps({"format": plans.FORMAT, "references": references, "takes": takes}, indent=2))
        for member, data in sorted(audio.items()):
            archive.writestr(member, data)
    command = [pixi(), "run", "--manifest-path", str(repo / "pixi.toml"), "voice-takes", "ingest", str(package)]
    if recast:
        # A voice approved here replaces one the game already has: its old takes go.
        command.append("--recast")
    result = subprocess.run(command, cwd=repo, capture_output=True, text=True)
    print(result.stdout, end="")
    if result.returncode != 0:
        print(result.stderr, end="", file=sys.stderr)
        raise SystemExit(f"The game refused the export; it is kept at {package}")
    exported = read_json(store.out / "exported.json")
    exported.setdefault("takes", {}).update(stamps)
    write_json(store.out / "exported.json", exported)
    plans.refresh(repo, store.plan_path)
    print(f"Ingested {len(references)} voice(s) and {len(takes)} take(s) into {repo}; commit them there.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--cast", type=lambda s: [v for v in s.split(",") if v], default=[])
    parser.add_argument("--candidates", type=int, default=CANDIDATES)
    parser.add_argument("--voice", type=lambda s: [v for v in s.split(",") if v], default=[])
    parser.add_argument("--only", type=lambda s: [v for v in s.split(",") if v], default=[], help="clip keys, <voice>/<line_id>")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--scope", choices=plans.SCOPES, help="only lines of this scope (default: both, generic first)")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    store = Store(args.out)
    current = plans.refresh(args.repo, store.plan_path)
    build = Build(store, None)
    args.cast = matching(args.cast, current.voices)
    args.voice = matching(args.voice, current.voices)

    flags = store.queue.states()
    todo = [c for c in current.clips.values() if store.state(c, flags) in ("missing", "stale")
            and (not args.voice or c.voice in args.voice) and (not args.scope or c.scope == args.scope)
            and store.reference(c.voice)]
    todo.sort(key=lambda c: c.order)
    if args.only:
        todo = [current.clips[k] for k in args.only if k in current.clips]
    elif args.sample:
        # Round-robin over voices, so a sample hears every cast voice.
        by_voice: dict[str, list[plans.Clip]] = {}
        for clip in todo:
            by_voice.setdefault(clip.voice, []).append(clip)
        spread = [clips[i] for i in range(max(map(len, by_voice.values()), default=0)) for clips in by_voice.values() if i < len(clips)]
        todo = spread[:args.sample]
    elif not args.all:
        todo = []

    try:
        if args.cast or todo:
            # Every run that spends GPU time finishes the English of cast candidates first:
            # a candidate is judged by its English, not by the language it was cast in.
            build.finish_previews()
        for voice in args.cast:
            for i in range(args.candidates):
                build.drain()
                build.cast(voice)
                print(f"cast {voice}: candidate {i + 1}/{args.candidates}", flush=True)
        for done, clip in enumerate(todo, start=1):
            build.drain()  # flags from the gallery first: someone is waiting on those
            try:
                build.record(clip)
                print(f"[{done}/{len(todo)}] {clip.key}", flush=True)
            except TakeFailed as failure:
                print(f"[{done}/{len(todo)}] {clip.key}: failed: {failure}", flush=True)
        if args.cast or todo:
            build.drain()
    except QuotaExhausted as spent:
        print(f"ZeroGPU allowance used up: {spent}\nRe-run the same command once it resets to continue.", flush=True)
    except SpaceUnavailable as down:
        print(f"The Space is not answering: {down}\nRe-run the same command once it is up to continue.", flush=True)

    if args.export:
        export(store, args.repo)
    report(store)
    flagged = store.queue.flagged()
    if flagged:
        print(f"{len(flagged)} flag(s) waiting; the gallery records them while it runs.")
    refused = [p for p in (store.out / "queue").glob("*@refused")]
    for path in refused:
        print(f"  refused: {path.name.removesuffix('@refused')}: {path.read_text()}")
    print("Review: pixi run voices-gallery")


if __name__ == "__main__":
    main()
